"""Download CORA water levels and waves at the points of a CoSMoS-waves netcdf.

Points (lat/lon per station) are read from the county CoSMoS waves netcdf. For each
point the nearest CORA node is found and water level, wave direction, significant
wave height and peak wave period are downloaded and saved to a single netcdf per county.

CORA data is stored in an S3 bucket made freely available via NOAA's Open Data
Dissemination (NODD) service: https://noaa-nos-cora-pds.s3.amazonaws.com/index.html

Parts of this code were guided by Signell, R. (2024). Reproducible Notebooks/
hurricane-ike-water-levels.
https://github.com/reproducible-notebooks/hurricane-ike-water-levels/tree/master

Datasets used (CORA-PAC-{product}-timeseries):
    fort.63        Hourly water levels
    swan_DIR.63    Hourly mean wave directions
    swan_HS.63     Hourly significant wave heights
    swan_TPS.63    Hourly spectral peak wave periods
"""

from datetime import datetime, timezone
from pathlib import Path

import fsspec
import intake
import numpy as np
import pandas as pd
import urllib3
import xarray as xr
import zarr

# --- Configuration ---------------------------------------------------------

COUNTY = "Whatcom"  # Clallam, IslandCounty, Jefferson, King, Kitsap, Mason, Pierce,
# SanJuan, Skagit, Snohomish, Thurston, Whatcom

POINTS_FOLDER = Path(r"D:\Data\Waves\Cosmos\000")
POINTS_FILE = "Reanalysis_and_Projected_CoSMoSwaves_{county}_sealevel000m.nc"
OUTPUT_FOLDER = Path(r"D:\Data\CORA")

DOMAIN = "PAC"
START_DATE = "1979-01-01"
END_DATE = "2026-01-01"
YEARS_PER_CHUNK = 5  # download in time chunks to limit memory use

# output name -> (CORA product, variable in the CORA dataset, units, scale factor)
VARIABLES = {
    "water_level": ("fort.63", "zeta", "m", 1 / 1000),  # CORA zeta is in mm
    "wave_direction": ("swan_DIR.63", "swan_DIR", "degrees", 1.0),
    "significant_wave_height": ("swan_HS.63", "swan_HS", "m", 1.0),
    "peak_wave_period": ("swan_TPS.63", "swan_TPS", "s", 1.0),
}

MAX_NODE_DISTANCE_KM = 2  # warn if nearest CORA node is farther than this
CORA_SOURCE = (
    "NOAA CORA, https://noaa-nos-cora-pds.s3.amazonaws.com/index.html#cora_pac/"
)

# Certificate verification is disabled for S3 (as in the original notebook).
VERIFY_SSL = False
if not VERIFY_SSL:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


# --- Helpers ---------------------------------------------------------------


def open_catalog():
    """Open the CORA intake catalog (separate catalogs exist for zarr 2 and 3)."""
    catalog_file = (
        "CORA_intake_zarr3.yml" if int(zarr.__version__[0]) > 2 else "CORA_intake.yml"
    )
    storage_options = {"anon": True, "client_kwargs": {"verify": VERIFY_SSL}}

    # Applies to every s3fs instance, including those created inside zarr/xarray.
    fsspec.config.conf["s3"] = storage_options

    return intake.open_catalog(
        "s3://noaa-nos-cora-pds/" + catalog_file, storage_options=storage_options
    )


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = (
        np.sin((lat2 - lat1) / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    )
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def load_points(county):
    """Return station ids, lats and lons from the county netcdf."""
    points_file = POINTS_FOLDER / POINTS_FILE.format(county=county)
    if not points_file.exists():
        raise FileNotFoundError(f"Points file not found: {points_file}")
    with xr.open_dataset(points_file) as pts:
        return (
            pts["station"].values,
            pts["lat"].values.astype(float),
            pts["lon"].values.astype(float),
        )


def find_nearest_nodes(ds, lats, lons):
    """Index of the nearest CORA node, and its distance in km, for each point."""
    node_y = ds["y"].values
    node_x = ds["x"].values
    nodes = np.empty(len(lats), dtype=int)
    dists = np.empty(len(lats))
    for i, (lat, lon) in enumerate(zip(lats, lons)):
        d = haversine(lat, lon, node_y, node_x)
        nodes[i] = np.argmin(d)
        dists[i] = d[nodes[i]]
    return nodes, dists


def load_variable(ds, var, nodes, start, end):
    """Load a variable at the given nodes (time, node) in time chunks."""
    unique_nodes, inverse = np.unique(nodes, return_inverse=True)
    edges = pd_date_edges(start, end)
    pieces = []
    for t0, t1 in zip(edges[:-1], edges[1:]):
        piece = ds[var].sel(time=slice(t0, t1)).isel(node=unique_nodes).load()
        # slice() is end-inclusive, so chunk edges overlap; deduplicated below
        pieces.append(piece)
        print(f"    {t0} to {t1}")
    data = xr.concat(pieces, dim="time")
    data = data.isel(time=~data.get_index("time").duplicated())
    return data.isel(node=inverse)


def pd_date_edges(start, end):
    """Chunk boundaries (as date strings) between start and end."""
    edges = list(
        pd.date_range(start, end, freq=f"{YEARS_PER_CHUNK}YS").strftime("%Y-%m-%d")
    )
    if edges[0] != start:
        edges.insert(0, start)
    if edges[-1] != end:
        edges.append(end)
    return edges


# --- Main ------------------------------------------------------------------


def main():
    print(f"County: {COUNTY}")
    stations, lats, lons = load_points(COUNTY)
    print(f"Found {len(stations)} points")

    catalog = open_catalog()
    datasets = {
        product: catalog[f"CORA-{DOMAIN}-{product}-timeseries"].to_dask()
        for product in {v[0] for v in VARIABLES.values()}
    }

    # All CORA products share the same mesh, so find nodes once.
    first = next(iter(datasets.values()))
    nodes, dists = find_nearest_nodes(first, lats, lons)
    far = dists > MAX_NODE_DISTANCE_KM
    if far.any():
        print(
            f"! Warning: {far.sum()} points have a nearest CORA node > {MAX_NODE_DISTANCE_KM} km away"
        )

    out_vars = {}
    for name, (product, var, units, scale) in VARIABLES.items():
        print(f"Downloading {name} ({product})...")
        data = load_variable(datasets[product], var, nodes, START_DATE, END_DATE)
        values = data.values * scale
        out_vars[name] = (("time", "station"), values, {"units": units})
        n_nan = int(np.isnan(values).all(axis=0).sum())
        if n_nan:
            print(f"! {n_nan} points have all-NaN {name} (dry or land nodes)")
        time = data["time"].values

    out = xr.Dataset(
        {name: (dims, vals, attrs) for name, (dims, vals, attrs) in out_vars.items()},
        coords={"time": time, "station": stations},
    )
    out["lat_point"] = ("station", lats)
    out["lon_point"] = ("station", lons)
    out["lat_cora"] = ("station", first["y"].values[nodes])
    out["lon_cora"] = ("station", first["x"].values[nodes])
    out["cora_node"] = ("station", nodes)
    out["cora_distance_km"] = ("station", dists, {"units": "km"})
    out.attrs = {
        "description": f"CORA {DOMAIN} water level and wave parameters at the nearest "
        f"CORA node to each {COUNTY} CoSMoS waves point",
        "county": COUNTY,
        "water_level_datum": "NAVD88",
        "time_zone": "gmt",
        "date_processed": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": CORA_SOURCE,
    }

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_FOLDER / f"CORA_{DOMAIN}_{COUNTY}.nc"
    out.to_netcdf(output_file)
    print(f"\nSaved {output_file}")


if __name__ == "__main__":
    main()

"""Statistics and POT extremes of CORA waves (Hs, Tp, direction) across the Salish Sea.

Uses the native unstructured CORA-PAC mesh nodes (swan_HS.63, swan_TPS.63, swan_DIR.63
timeseries datasets; hourly, 1979-2025), thinned to one node per THIN_DEG cell.
Nodes are processed in resumable batches, each written to OUTPUT_FOLDER/batches.

Per node
  * Statistics: mean, std, min, 25/50/75th percentiles, max for Hs and Tp. Direction
    uses circular statistics: vector-mean direction, circular std sqrt(-2 ln R),
    resultant length R, and quartiles taken from angular offsets about the circular
    mean (so 359 deg and 1 deg are neighbours). Direction is kept in the CORA
    convention (going-to, degrees clockwise from north).
  * Extremes: ForwardStop POT on Hs with 72 h declustering, empirical and GPD return
    levels (workflow of SLRproject/ExtremeStorms/CreateLayer_ExtremeWaves.py). Hs, Tp
    and direction are sampled at each node's declustered events.

Outputs (OUTPUT_FOLDER)
    CoraMap_Stats.nc            statistics + POT threshold + return levels per node with lat/lon coordinates
    CoraMap_Extremes_Events.nc  Hs/Tp/direction at declustered events (station x event) with lat/lon coordinates
    CoraMap_Extremes.nc         return levels and thresholds with lat/lon coordinates

Run from the CloudProcess conda environment:
    python CoraMap_Process.py
"""

import gc
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import fsspec
import intake
import numpy as np
import urllib3
import xarray as xr
import zarr
from dask import compute as dask_compute
from dask.distributed import Client, LocalCluster
from scipy import stats as scipy_stats

sys.path.insert(0, r"C:\Users\kaip461\github\Kai_Python\General_Functions")
from POT_Extremes_XR import compute_return_intervals_forwardstop_map  # noqa: E402

# --- Configuration ---------------------------------------------------------

OUTPUT_FOLDER = Path(r"D:\CoraMap")
BATCH_FOLDER = OUTPUT_FOLDER / "batches"

REGION = (-124.9, -122.0, 46.0, 49.2)  # lon_min, lon_max, lat_min, lat_max (full Washington region from CoraMap_Plot.py)
THIN_DEG = 0.01  # keep one node per THIN_DEG x THIN_DEG cell
BATCH_NODE_SPAN = (
    400  # node-index span per batch (zarr chunks are 200 nodes x 35064 hours)
)
N_WORKERS = 24  # parallel S3 downloads and Dask POT workers
PREFETCH = 4  # batches downloaded ahead of processing (~0.5 GB each); bounds RAM use

# output name -> (CORA product, variable)
PRODUCTS = {
    "Hs": ("swan_HS.63", "swan_HS"),
    "Tp": ("swan_TPS.63", "swan_TPS"),
    "Dir": ("swan_DIR.63", "swan_DIR"),
}
RPs = np.array([1, 5, 10, 20, 50, 100])
N_BOOT = 100  # reduced from 300 (CreateLayer_ExtremeWaves) for speed

CORA_SOURCE = (
    "NOAA CORA, https://noaa-nos-cora-pds.s3.amazonaws.com/index.html#cora_pac/"
)

# Set CORA_VERIFY_SSL=1 to enforce certificate verification; the default (0) disables it
# for testing on networks whose proxy/inspection certificate breaks S3 access.
VERIFY_SSL = os.environ.get("CORA_VERIFY_SSL", "0").lower() in ("1", "true", "yes")
if not VERIFY_SSL:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
# Applied at import so every s3fs instance (threads, intake, zarr) inherits it.
fsspec.config.conf["s3"] = {"anon": True, "client_kwargs": {"verify": VERIFY_SSL}}


# --- CORA access -----------------------------------------------------------


def open_datasets():
    """Lazily open the CORA-PAC swan timeseries datasets."""
    catalog_file = (
        "CORA_intake_zarr3.yml" if int(zarr.__version__[0]) > 2 else "CORA_intake.yml"
    )
    storage_options = {"anon": True, "client_kwargs": {"verify": VERIFY_SSL}}
    fsspec.config.conf["s3"] = storage_options
    catalog = intake.open_catalog(
        "s3://noaa-nos-cora-pds/" + catalog_file, storage_options=storage_options
    )
    return {
        name: catalog[f"CORA-PAC-{product}-timeseries"].to_dask()
        for name, (product, _) in PRODUCTS.items()
    }


def select_nodes(ds):
    """Sorted node indices: wet nodes in REGION, thinned to one per THIN_DEG cell."""
    x, y, depth = ds["x"].values, ds["y"].values, ds["depth"].values
    inside = (
        (x >= REGION[0])
        & (x <= REGION[1])
        & (y >= REGION[2])
        & (y <= REGION[3])
        & (depth > 0)
    )
    idx = np.where(inside)[0]
    cx = np.floor((x[idx] - REGION[0]) / THIN_DEG)
    cy = np.floor((y[idx] - REGION[2]) / THIN_DEG)
    # keep the node closest to each cell centre
    dist = np.hypot(
        x[idx] - (REGION[0] + (cx + 0.5) * THIN_DEG),
        y[idx] - (REGION[2] + (cy + 0.5) * THIN_DEG),
    )
    order = np.lexsort((dist, cy, cx))
    _, first = np.unique(
        np.stack([cx[order], cy[order]], axis=1), axis=0, return_index=True
    )
    return np.sort(idx[order][first])


def download(datasets, nodes):
    """Load Hs, Tp and direction (time, station) for the given node indices."""
    out = {}
    for name, (_, var) in PRODUCTS.items():
        out[name] = datasets[name][var].isel(node=nodes).load().values.astype("float32")
    return out


# --- Statistics ------------------------------------------------------------


def circular_stats(direction):
    """Circular statistics of directions in degrees along axis 0 (time, station).
    
    Uses scipy.stats for circular mean and standard deviation, with custom
    quantile handling for circular data.
    """
    # Convert to radians for scipy functions
    rad = np.deg2rad(direction.astype("float64"))
    
    # scipy.stats.circmean computes mean direction
    # high=360 to wrap at 360 degrees, reduce=True to handle NaN correctly
    mean = np.empty(direction.shape[1], dtype="float64")
    r = np.empty(direction.shape[1], dtype="float64")
    std = np.empty(direction.shape[1], dtype="float64")
    
    for i in range(direction.shape[1]):
        col = rad[:, i]
        valid = ~np.isnan(col)
        if valid.sum() > 0:
            # scipy.stats.circmean returns mean in radians
            mean[i] = np.rad2deg(scipy_stats.circmean(col[valid], high=2*np.pi, low=0))
            # scipy.stats.circstd returns std in radians
            std[i] = np.rad2deg(scipy_stats.circstd(col[valid], high=2*np.pi, low=0))
            # Resultant vector length (R) from scipy
            s = np.nanmean(np.sin(col))
            c = np.nanmean(np.cos(col))
            r[i] = np.hypot(s, c)
        else:
            mean[i] = np.nan
            std[i] = np.nan
            r[i] = np.nan
    
    # Ensure mean is in [0, 360) range
    mean = mean % 360.0
    
    # Compute quantiles as offsets from circular mean
    offset = np.empty_like(direction, dtype="float64")
    for i in range(direction.shape[1]):
        offset_val = (direction[:, i] - mean[i] + 180.0) % 360.0 - 180.0
        offset[:, i] = offset_val
    
    q25, q50, q75 = np.nanquantile(offset, [0.25, 0.5, 0.75], axis=0)
    
    return {
        "Dir_mean": mean,
        "Dir_std": std,
        "Dir_R": r,
        "Dir_q25": (mean + q25) % 360.0,
        "Dir_q50": (mean + q50) % 360.0,
        "Dir_q75": (mean + q75) % 360.0,
    }


def scalar_stats(name, values):
    q25, q50, q75 = np.nanquantile(values, [0.25, 0.5, 0.75], axis=0)
    return {
        f"{name}_mean": np.nanmean(values, axis=0),
        f"{name}_std": np.nanstd(values, axis=0),
        f"{name}_min": np.nanmin(values, axis=0),
        f"{name}_q25": q25,
        f"{name}_q50": q50,
        f"{name}_q75": q75,
        f"{name}_max": np.nanmax(values, axis=0),
    }


def compute_stats(data):
    stats = {}
    stats.update(scalar_stats("Hs", data["Hs"]))
    stats.update(scalar_stats("Tp", data["Tp"]))
    stats.update(circular_stats(data["Dir"]))
    # direction (going-to) of the largest wave in the record
    imax = np.nanargmax(data["Hs"], axis=0)
    stats["Dir_at_Hs_max"] = data["Dir"][imax, np.arange(data["Dir"].shape[1])]
    return stats


# --- Extremes --------------------------------------------------------------


def slice_at_extreme_indices(ds, extreme_indices_ds):
    """Sample ds at each station's declustered extreme times (station x event)."""
    indices = extreme_indices_ds["extreme_time_index"]
    valid = indices >= 0
    selected = ds.isel(time=indices.where(valid, 0))
    for name, variable in selected.data_vars.items():
        if "station" in variable.dims and "event" in variable.dims:
            selected[name] = variable.where(valid)
    selected["pot_threshold"] = extreme_indices_ds["pot_threshold"]
    selected["n_events"] = extreme_indices_ds["n_events"]
    selected.attrs.update(extreme_indices_ds.attrs)
    for attr in ("units", "calendar", "long_name"):
        selected["time"].attrs.pop(attr, None)
    return selected


def run_pot(data, time, nodes):
    """POT on Hs; returns (results, events dataset) for one batch."""
    ds = xr.Dataset(
        {
            "Hs": (("time", "station"), data["Hs"], {"units": "m"}),
            "Tp": (("time", "station"), data["Tp"], {"units": "s"}),
            "Dir": (("time", "station"), data["Dir"], {"units": "degrees_going_to"}),
        },
        coords={"time": time, "station": nodes},
    )
    da = ds["Hs"].chunk({"time": -1, "station": 2})
    results, extreme_indices = compute_return_intervals_forwardstop_map(
        da,
        RPs=RPs,
        r="72h",
        l=30,
        method="both",
        fitter_method="mle",
        n_boot=N_BOOT,
        pct_low=97.5,
        pct_high=99.95,
        exceed_per_year_min=1,
        exceed_per_year_max=5,
        return_extremes=True,
    )
    results, extreme_indices = dask_compute(results, extreme_indices)
    events = slice_at_extreme_indices(ds, extreme_indices).load()
    return results, events


# --- Batch handling --------------------------------------------------------


def netcdf_safe(ds):
    """Convert boolean/None attributes, which NetCDF4 cannot store, to int/str."""

    def fix(attrs):
        for k, v in list(attrs.items()):
            if isinstance(v, (bool, np.bool_)):
                attrs[k] = int(v)
            elif v is None:
                attrs[k] = "None"

    fix(ds.attrs)
    for v in ds.variables.values():
        fix(v.attrs)
    return ds


def process_batch(i, nodes, data, time, ds0):
    stats = compute_stats(data)
    results, events = run_pot(data, time, nodes)
    out = results.copy()
    for k, v in stats.items():
        out[k] = ("station", v.astype("float32"))
    out = out.assign_coords(station=nodes)
    # Add lon and lat as coordinates so they're properly indexed by station
    out = out.assign_coords(
        lon=("station", ds0["x"].values[nodes].astype("float32")),
        lat=("station", ds0["y"].values[nodes].astype("float32")),
    )
    netcdf_safe(out).to_netcdf(BATCH_FOLDER / f"batch_{i:04d}_stats.nc")
    netcdf_safe(events).to_netcdf(BATCH_FOLDER / f"batch_{i:04d}_events.nc")


def with_lonlat(ds, ds0, keep):
    """Attach lon/lat by node index (older batch files lack them) and keep only current nodes.

    Batches from earlier REGION/THIN_DEG settings may overlap or lie outside the region.
    """
    ds = ds.sel(station=ds["station"].isin(keep))
    nodes = ds["station"].values.astype(int)
    return ds.assign_coords(
        lon=("station", ds0["x"].values[nodes].astype("float32")),
        lat=("station", ds0["y"].values[nodes].astype("float32")),
    )


def merge_batches(attrs, ds0, keep):
    stats_files = sorted(BATCH_FOLDER.glob("batch_*_stats.nc"))
    event_files = sorted(BATCH_FOLDER.glob("batch_*_events.nc"))
    stats = xr.concat(
        [with_lonlat(xr.load_dataset(f), ds0, keep) for f in stats_files],
        dim="station",
    )
    _, first = np.unique(stats["station"].values, return_index=True)
    stats = stats.isel(station=np.sort(first))
    missing = np.setdiff1d(keep, stats["station"].values)
    if missing.size:
        print(
            f"WARNING: {missing.size} selected nodes have no batch results; "
            "delete the batches folder and re-run"
        )
    stats.attrs.update(attrs)
    stats.attrs["direction_convention"] = (
        "CORA swan_DIR: direction from which waves come (meteorological convention), degrees clockwise from north; "
        "Dir_* variables use circular statistics"
    )
    stats.to_netcdf(OUTPUT_FOLDER / "CoraMap_Stats.nc")

    events = []
    for f in event_files:
        e = with_lonlat(xr.load_dataset(f), ds0, keep)
        events.append(e.assign_coords(event=np.arange(e.sizes["event"])))
    events = xr.concat(events, dim="station", join="outer")
    _, first = np.unique(events["station"].values, return_index=True)
    events = events.isel(station=np.sort(first))
    events.attrs.update(attrs)
    events.attrs["event_selection"] = (
        "Hs, Tp, direction sampled at each node's declustered Hs POT events"
    )
    events.to_netcdf(
        OUTPUT_FOLDER / "CoraMap_Extremes_Events.nc",
        encoding={v: {"zlib": True, "complevel": 4} for v in events.data_vars},
    )
    
    # Create CoraMap_Extremes.nc with return levels and coordinates
    # Extract return level variables and coordinates from stats
    return_level_vars = [v for v in stats.data_vars if v.startswith("return_level")]
    threshold_vars = [v for v in stats.data_vars if v.startswith("pot_threshold")]
    extremes = stats[return_level_vars + threshold_vars + ["lon", "lat"]].copy()
    extremes.attrs.update(attrs)
    extremes.attrs["description"] = "CORA-PAC wave return levels, thresholds, and extremes"
    extremes.attrs["variables"] = "Return levels for specified return periods from GPD fitting and empirical methods"
    extremes.to_netcdf(OUTPUT_FOLDER / "CoraMap_Extremes.nc")
    
    print(f"Wrote {OUTPUT_FOLDER / 'CoraMap_Stats.nc'}, CoraMap_Extremes_Events.nc, and CoraMap_Extremes.nc")


def main():
    BATCH_FOLDER.mkdir(parents=True, exist_ok=True)
    datasets = open_datasets()
    ds0 = datasets["Hs"]
    time = ds0["time"].values
    nodes = select_nodes(ds0)
    # Nodes sharing a zarr chunk are downloaded together, so each chunk is read once.
    group = nodes // BATCH_NODE_SPAN
    batches = [nodes[group == g] for g in np.unique(group)]
    pending = [
        i
        for i in range(len(batches))
        if not (BATCH_FOLDER / f"batch_{i:04d}_events.nc").exists()
    ]
    print(f"{len(nodes)} nodes, {len(batches)} batches, {len(pending)} to process")

    cluster = LocalCluster(processes=True, n_workers=N_WORKERS, threads_per_worker=1)
    client = Client(cluster)
    print("Dask dashboard:", cluster.dashboard_link)

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        queue, it = deque(), iter(pending)

        def fill():
            while len(queue) < PREFETCH:
                i = next(it, None)
                if i is None:
                    return
                queue.append((i, pool.submit(download, datasets, batches[i])))

        fill()
        while queue:
            i, fut = queue.popleft()
            data = fut.result()
            fill()
            process_batch(i, batches[i], data, time, ds0)
            del data, fut  # release the batch's memory before the next one
            gc.collect()
            print(
                f"batch {i + 1}/{len(batches)} done ({datetime.now():%H:%M:%S})",
                flush=True,
            )

    client.close()
    cluster.close()

    merge_batches(
        {
            "description": "CORA-PAC wave statistics and Hs POT extremes, Salish Sea",
            "source": CORA_SOURCE,
            "thin_deg": THIN_DEG,
            "period": f"{str(time[0])[:10]} to {str(time[-1])[:10]}",
            "n_boot": N_BOOT,
            "date_processed": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        ds0,
        nodes,
    )


if __name__ == "__main__":
    main()

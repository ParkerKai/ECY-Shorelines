"""Generate CORA extraction stations along a depth contour of the Washington outer coast.

Cape Flattery to the Columbia River mouth. The full CORA-PAC mesh is too dense to
extract everywhere, so this picks a subset of mesh nodes that lie close to a chosen
depth contour (default 20 m) at roughly a chosen straight-line spacing between neighbouring stations (default 5 km).
Only station locations are produced here; the CORA time series are downloaded in a
later step.

Steps
  1. Build the depth contour from the CONED West Coast DEM tiles (Cora_DEM_Contour.py,
     run in the `geoprocessing` env; skipped if the contour file already exists).
  2. Read the CORA-PAC mesh (x, y, depth) from the S3 intake catalog.
  3. Measure each candidate node's alongshore chainage along the contour and its
     distance/depth mismatch, then choose one node per spacing interval.

Outputs (OUTPUT_FOLDER; the plot is drawn by Cora_PlotStations.py in the geoprocessing env)
    CoraStations_<depth>m_<spacing>km.gpkg   layers: stations (points), contour (lines)
    CoraStations_<depth>m_<spacing>km.png    map of stations over the contour

Station attributes: station_id, cora_node (0-based index on the CORA `node` dimension,
use ds.isel(node=cora_node)), lon, lat, cora_depth_m, dist_to_contour_m, chainage_km
(alongshore distance, south to north), dist_to_prev_km (straight-line distance to the previous station), and the CORA catalog/product/variable names.

Run from the CloudProcess conda environment:
    python Cora_GenerateStations.py
Edit SPACING_KM, DEPTH_M and REBUILD_CONTOUR in the Configuration section.
"""

import os
import subprocess
import sys
from pathlib import Path

import fsspec
import geopandas as gpd
import intake
import numpy as np
import urllib3
import zarr
from pyproj import Transformer
from scipy.ndimage import gaussian_filter1d
import shapely
from shapely.geometry import LineString

# --- Configuration ---------------------------------------------------------

OUTPUT_FOLDER = Path(r"D:\Data\CORA\CoraStations_OuterCoast")
CONTOUR_PYTHON = (
    r"C:\Users\kaip461\AppData\Local\miniforge3\envs\geoprocessing\python.exe"
)
SCRIPT_DIR = Path(__file__).resolve().parent  # holds the Cora_DEM_Contour / Cora_PlotStations helpers

SPACING_KM = 1.0  # straight-line distance between consecutive stations
DEPTH_M = 20.0  # target depth, positive down
REBUILD_CONTOUR = False  # True to regenerate the contour even if the file exists
SMOOTH_CONTOUR_M = 1000.0  # light smoothing of the contour before picking stations; 0 disables
MIN_STRAIGHT_FRAC = 0.7  # min straight-line gap as a fraction of SPACING_KM (0 = pure along-contour spacing)
MAX_DIST_KM = 1.5  # candidate nodes must be within this distance of the contour
DEPTH_TOL_FRAC = 0.5  # and within this fraction of the target depth (20 m -> 10-30 m)
DEPTH_WEIGHT_M = 100.0  # cost = dist_m + DEPTH_WEIGHT_M * |node depth - target depth| (m)
UTM = "EPSG:32610"

CORA_PRODUCT_TEMPLATE = "CORA-PAC-{product}-timeseries"
CORA_PRODUCTS = {"Hs": "swan_HS.63", "Tp": "swan_TPS.63", "Dir": "swan_DIR.63"}
CORA_SOURCE = (
    "NOAA CORA, https://noaa-nos-cora-pds.s3.amazonaws.com/index.html#cora_pac/"
)

VERIFY_SSL = os.environ.get("CORA_VERIFY_SSL", "0").lower() in ("1", "true", "yes")
if not VERIFY_SSL:
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
fsspec.config.conf["s3"] = {"anon": True, "client_kwargs": {"verify": VERIFY_SSL}}


# --- Contour ---------------------------------------------------------------


def run_helper(code):
    """Run helper code in the geoprocessing env (rasterio/matplotlib live there)."""
    subprocess.run([CONTOUR_PYTHON, "-c", code], check=True, cwd=SCRIPT_DIR)


def ensure_contour(path, depth):
    if path.exists():
        print(f"Using existing contour {path}")
        return
    print("Building contour from DEM tiles...")
    run_helper(
        f"import Cora_DEM_Contour as m; m.build_contour({float(depth)!r}, {str(path)!r})"
    )


def smooth_line(line, tol_m, resample_m=25.0):
    """Resample a line evenly and Gaussian-smooth its vertices; end points stay fixed."""
    if tol_m <= 0 or line.length < 3 * tol_m:
        return line
    n = max(int(line.length / resample_m), 4)
    d = np.linspace(0, line.length, n)
    xy = np.array([line.interpolate(s).coords[0] for s in d])
    sigma = tol_m / 2 / (line.length / (n - 1))  # tolerance -> samples
    sm = gaussian_filter1d(xy, sigma, axis=0, mode="nearest")
    sm[0], sm[-1] = xy[0], xy[-1]
    return LineString(sm)


def ordered_segments(contour_utm):
    """Smoothed contour pieces oriented south->north and sorted south->north, with chainage offsets."""
    segs = []
    for g in contour_utm.geometry:
        for part in getattr(g, "geoms", [g]):
            c = np.asarray(part.coords)
            if c[0, 1] > c[-1, 1]:
                c = c[::-1]
            segs.append(smooth_line(LineString(c), SMOOTH_CONTOUR_M))
    segs.sort(key=lambda s: s.coords[0][1])
    offsets = np.concatenate([[0.0], np.cumsum([s.length for s in segs])[:-1]])
    return segs, offsets


# --- CORA access -----------------------------------------------------------


def open_cora_mesh():
    """Return CORA mesh x (lon), y (lat), depth arrays (node order)."""
    catalog_file = (
        "CORA_intake_zarr3.yml" if int(zarr.__version__[0]) > 2 else "CORA_intake.yml"
    )
    storage_options = {"anon": True, "client_kwargs": {"verify": VERIFY_SSL}}
    catalog = intake.open_catalog(
        "s3://noaa-nos-cora-pds/" + catalog_file, storage_options=storage_options
    )
    ds = catalog[
        CORA_PRODUCT_TEMPLATE.format(product=CORA_PRODUCTS["Hs"])
    ].to_dask()
    return ds["x"].values, ds["y"].values, ds["depth"].values


# --- Station selection -----------------------------------------------------


def select_stations(lon, lat, depth_arr, segs, offsets, spacing_m, depth):
    to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    minx = min(s.bounds[0] for s in segs) - MAX_DIST_KM * 1000
    maxx = max(s.bounds[2] for s in segs) + MAX_DIST_KM * 1000
    miny = min(s.bounds[1] for s in segs) - MAX_DIST_KM * 1000
    maxy = max(s.bounds[3] for s in segs) + MAX_DIST_KM * 1000

    # coarse prefilter in lon/lat before projecting the whole mesh
    ok = (
        (depth_arr > 0)
        & (np.abs(depth_arr - depth) <= DEPTH_TOL_FRAC * depth)
        & (lon > -125.5)
        & (lon < -123.5)
        & (lat > 46.0)
        & (lat < 48.7)
    )
    idx = np.where(ok)[0]
    x, y = to_utm.transform(lon[idx], lat[idx])
    keep = (x > minx) & (x < maxx) & (y > miny) & (y < maxy)
    idx, x, y = idx[keep], x[keep], y[keep]

    # nearest contour piece, distance and chainage for each candidate
    dist = np.full(len(idx), np.inf)
    chain = np.zeros(len(idx))
    pts = shapely.points(x, y)
    for seg, off in zip(segs, offsets):
        d = shapely.distance(seg, pts)
        better = d < dist
        c = shapely.line_locate_point(seg, pts)
        dist[better] = d[better]
        chain[better] = off + c[better]
    near = dist <= MAX_DIST_KM * 1000
    idx, dist, chain, x, y = idx[near], dist[near], chain[near], x[near], y[near]
    if idx.size == 0:
        raise SystemExit("No CORA nodes near the contour; relax MAX_DIST_KM/DEPTH_TOL_FRAC")

    cost = dist + DEPTH_WEIGHT_M * np.abs(depth_arr[idx] - depth)
    S = spacing_m
    chosen = [int(np.argmin(np.where(chain <= chain.min() + S / 2, cost, np.inf)))]
    # Walk south->north: the next station is the first node along the contour that is
    # at least S (straight line) from the previous one, refined among its neighbours.
    while True:
        cur = chosen[-1]
        ahead = np.where(chain > chain[cur])[0]
        if ahead.size == 0:
            break
        d = np.hypot(x[ahead] - x[cur], y[ahead] - y[cur])
        # Hybrid rule: spacing is mainly set along the contour (target chainage + S), while a
        # minimum straight-line distance stops stations crowding or zig-zagging across it.
        far = d >= MIN_STRAIGHT_FRAC * S
        if not far.any():
            break
        target = chain[cur] + S
        c_center = max(target, chain[ahead[far]].min())
        pool = ahead[far & (np.abs(chain[ahead] - c_center) <= 0.25 * S)]
        if pool.size == 0:  # gap in usable nodes: take the next far node past the target
            beyond = far & (chain[ahead] >= target)
            if not beyond.any():
                break
            c_center = chain[ahead[beyond]].min()
            pool = ahead[far & (np.abs(chain[ahead] - c_center) <= 0.25 * S)]
        chosen.append(int(pool[np.argmin(cost[pool])]))
    chosen = np.array(chosen)
    return idx[chosen], dist[chosen], chain[chosen], idx, chain, x[chosen], y[chosen]


# --- Main ------------------------------------------------------------------


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    tag = f"{DEPTH_M:g}m_{SPACING_KM:g}km"
    contour_file = OUTPUT_FOLDER / f"contour_{DEPTH_M:g}m.gpkg"
    if REBUILD_CONTOUR and contour_file.exists():
        contour_file.unlink()
    ensure_contour(contour_file, DEPTH_M)

    contour = gpd.read_file(contour_file, layer="contour")
    segs, offsets = ordered_segments(contour.to_crs(UTM))
    # keep the smoothed contour that was actually used for the output/plot
    contour = gpd.GeoDataFrame(
        {"depth_m": DEPTH_M, "length_km": [s.length / 1000 for s in segs]},
        geometry=segs,
        crs=UTM,
    ).to_crs("EPSG:4326")

    print("Reading CORA mesh...")
    lon, lat, depth_arr = open_cora_mesh()
    nodes, dist, chain, cand_idx, cand_chain, sx, sy = select_stations(
        lon, lat, depth_arr, segs, offsets, SPACING_KM * 1000, DEPTH_M
    )
    step = np.concatenate([[np.nan], np.hypot(np.diff(sx), np.diff(sy)) / 1000])

    stations = gpd.GeoDataFrame(
        {
            "station_id": [f"WA_OC_{i + 1:03d}" for i in range(len(nodes))],
            "cora_node": nodes.astype("int64"),
            "lon": lon[nodes],
            "lat": lat[nodes],
            "cora_depth_m": depth_arr[nodes],
            "dist_to_contour_m": dist,
            "chainage_km": chain / 1000,
            "dist_to_prev_km": step,
            "target_depth_m": DEPTH_M,
            "spacing_km": SPACING_KM,
            "cora_catalog_entries": ",".join(
                CORA_PRODUCT_TEMPLATE.format(product=p) for p in CORA_PRODUCTS.values()
            ),
            "cora_variables": "swan_HS,swan_TPS,swan_DIR",
            "cora_source": CORA_SOURCE,
        },
        geometry=gpd.points_from_xy(lon[nodes], lat[nodes]),
        crs="EPSG:4326",
    )
    out = OUTPUT_FOLDER / f"CoraStations_{tag}.gpkg"
    if out.exists():
        out.unlink()
    stations.to_file(out, layer="stations", driver="GPKG")
    contour.to_file(out, layer="contour", driver="GPKG")
    gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon[cand_idx], lat[cand_idx]), crs="EPSG:4326").to_file(out, layer="candidates", driver="GPKG")
    gaps = step[1:]
    print(
        f"{len(stations)} stations; straight-line spacing km: median {np.median(gaps):.2f}, "
        f"min {gaps.min():.2f}, max {gaps.max():.2f}; mean contour distance "
        f"{dist.mean():.0f} m -> {out}"
    )

    run_helper(f"import Cora_PlotStations as m; m.plot_stations({str(out)!r})")


if __name__ == "__main__":
    main()

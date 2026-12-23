#!/usr/bin/env python3
"""
Bin and polygonize saltwater-intrusion (SWI) depth rasters.

For every .tif/.tiff under ROOT_DIR (organized by county), the raster is read,
binned using the user-defined depth_bins, polygonized, and written as a shapefile.

Usage:
  1) Edit the CONFIG section.
  2) Run: python Create_SwiPolygons.py
"""

# -------------------------
# CONFIG — EDIT THESE VALUES
# -------------------------
ROOT_DIR = r"D:\Data\Groundwater\swi"
OUTDIR = r"D:\Data\Groundwater\swi_bins"

# Bin definitions. "ID" values are written to the raster-bin field; other keys are
# carried through as attributes.
import numpy as np

depth_bins = {
    "ID": np.array([1, 2, 3], dtype="int16"),
    "Category": ["Very Shallow", "Shallow", "Medium"],
    "Label_m": [ "<-15", "-15 to -50", "-50 to -100"],
    "Label_ft": [ "<-50", "-50 to -165", "-165 to -330"],
}

# Bin edges in the raster's units (meters, depth is negative), descending,
# length = number of bins + 1.
# Bin i covers BIN_EDGES[i] > value >= BIN_EDGES[i+1]. Values outside are dropped.
BIN_EDGES = [float("inf"), -15, -50, -150]

NODATA_OVERRIDE = None  # e.g., -9999 if rasters lack NoData; otherwise None
MIN_PIXELS = None  # drop polygons smaller than this many pixels (None = keep all)
FIX_INVALID_GEOMETRIES = True
OVERWRITE = True

# --- Resampling (bilinear, before smoothing). Assumes a projected CRS in meters ---
TARGET_RES = 10  # output cell size [m]; None = keep native resolution

# --- Smoothing (applied to the resampled continuous raster before binning) ---
SMOOTHING = True
SMOOTH_SIGMA = 2  # sigma [pixels at TARGET_RES]
SMOOTH_TRUNCATE = 4

# --- NoData threshold (applied after smoothing) ---
NODATA_ABOVE = 1  # values greater than this become NoData (excluded); None = disabled
# -------------------------
# END CONFIG
# -------------------------

from pathlib import Path

import geopandas as gpd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import shapes
from scipy.ndimage import gaussian_filter
from shapely.geometry import shape


def smooth_gaussian(arr, nodata, sigma, truncate):
    """NaN/nodata-aware Gaussian smoothing: gaussian(V) / gaussian(W)."""
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    v = np.where(valid, arr, 0.0)
    w = valid.astype("float64")
    num = gaussian_filter(v, sigma=sigma, truncate=truncate, mode="reflect")
    den = gaussian_filter(w, sigma=sigma, truncate=truncate, mode="reflect")
    out = np.full(arr.shape, np.nan, dtype="float64")
    ok = valid & (den > 1e-6)  # keep original valid footprint
    out[ok] = num[ok] / den[ok]
    return out


def log(msg: str):
    print(f"[swi] {msg}")


def validate_bins(bins, edges):
    n = len(bins["ID"])
    for key, val in bins.items():
        if len(val) != n:
            raise ValueError(f"depth_bins['{key}'] has {len(val)} entries; expected {n}.")
    if len(edges) != n + 1:
        raise ValueError(f"BIN_EDGES needs {n + 1} values for {n} bins; got {len(edges)}.")
    if np.any(np.diff(edges) >= 0):
        raise ValueError("BIN_EDGES must be strictly decreasing (depths are negative).")


def bin_array(arr, nodata, bins, edges):
    """Return an int16 array of bin IDs (0 = unbinned / nodata)."""
    ids = np.asarray(bins["ID"], dtype="int16")
    n = len(ids)
    # Edges are descending; digitize needs ascending, so flip and re-map the index.
    idx = (n - 1) - (np.digitize(arr, np.asarray(edges)[::-1]) - 1)
    valid = (idx >= 0) & (idx < n) & np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    out = np.zeros(arr.shape, dtype="int16")
    out[valid] = ids[idx[valid]]
    return out


def polygonize(binned, transform, crs, bins, county, min_pixels, fix_invalid):
    mask = binned != 0
    geoms, vals = [], []
    for geom, value in shapes(binned, mask=mask, transform=transform, connectivity=4):
        geoms.append(shape(geom))
        vals.append(int(value))

    cols = ["ID"] + [k for k in bins if k != "ID"]
    if not geoms:
        return gpd.GeoDataFrame(columns=["County"] + cols + ["geometry"], crs=crs)

    gdf = gpd.GeoDataFrame({"ID": vals}, geometry=geoms, crs=crs)
    lookup = {int(i): n for n, i in enumerate(bins["ID"])}
    pos = gdf["ID"].map(lookup)
    for key in cols[1:]:
        values = np.asarray(bins[key], dtype=object)
        gdf[key] = values[pos.to_numpy()]
    gdf.insert(0, "County", county)

    if fix_invalid:
        gdf["geometry"] = gdf.geometry.apply(
            lambda g: g if g.is_valid else g.buffer(0)
        )
        gdf = gdf[~gdf.geometry.is_empty]

    if min_pixels:
        px_area = abs(transform.a * transform.e)
        gdf = gdf[gdf.area >= min_pixels * px_area]

    return gdf.reset_index(drop=True)


def process_file(tif, outdir, bins, edges):
    county = tif.parent.name
    out_path = outdir / county / f"{tif.stem}_bins.shp"
    if out_path.exists() and not OVERWRITE:
        log(f"Skipping existing {out_path}")
        return

    with rasterio.open(tif) as src:
        nodata = NODATA_OVERRIDE if NODATA_OVERRIDE is not None else src.nodata
        transform, crs = src.transform, src.crs
        out_shape = (src.height, src.width)
        if TARGET_RES:
            out_shape = (
                max(1, round(src.height * abs(transform.e) / TARGET_RES)),
                max(1, round(src.width * abs(transform.a) / TARGET_RES)),
            )
        arr = src.read(
            1, out_shape=out_shape, resampling=Resampling.bilinear
        ).astype("float64")
        if out_shape != (src.height, src.width):
            transform = transform * Affine.scale(
                src.width / out_shape[1], src.height / out_shape[0]
            )

    # Nodata cells become NaN so they are ignored from here on
    if nodata is not None:
        arr[arr == nodata] = np.nan
    if SMOOTHING and SMOOTH_SIGMA > 0:
        arr = smooth_gaussian(arr, None, SMOOTH_SIGMA, SMOOTH_TRUNCATE)
    if NODATA_ABOVE is not None:
        arr[arr > NODATA_ABOVE] = np.nan
    binned = bin_array(arr, None, bins, edges)
    gdf = polygonize(binned, transform, crs, bins, county, MIN_PIXELS, FIX_INVALID_GEOMETRIES)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_path, driver="ESRI Shapefile")
    log(f"{tif.name}: {len(gdf)} polygons -> {out_path}")


def main():
    validate_bins(depth_bins, BIN_EDGES)
    files = sorted(
        p for p in Path(ROOT_DIR).rglob("*") if p.suffix.lower() in (".tif", ".tiff")
    )
    if not files:
        raise FileNotFoundError(f"No GeoTIFFs found under {ROOT_DIR}")
    log(f"Found {len(files)} rasters")
    for tif in files:
        process_file(tif, Path(OUTDIR), depth_bins, BIN_EDGES)


if __name__ == "__main__":
    main()

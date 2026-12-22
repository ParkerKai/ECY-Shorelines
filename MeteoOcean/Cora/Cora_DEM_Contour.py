"""Build a continuous depth contour for the Washington outer coast from the CONED DEM tiles.

Helper for Cora_GenerateStations.py (which calls it automatically). Needs rasterio,
contourpy, shapely, geopandas, pyproj, so run it in the `geoprocessing` conda env:
    python Cora_DEM_Contour.py   (edit DEPTH_M and OUT_FILE under __main__)

Each tile is read decimated (area-averaged) onto one common UTM10N grid, so the tiles
mosaic into a single seamless raster before the contour is traced. Depth is positive
down on NAVD88 (DEM elevation = -depth).
"""

from pathlib import Path

import contourpy
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import gaussian_filter1d
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import LineString, Polygon

DEM_FOLDERS = [
    Path(r"D:\Data\DEM\Coned\WestCoast"),
    Path(
        r"D:\Data\DEM\Coned\StraitJuanDeFuca"
    ),  # covers Cape Flattery / north of 48.15N
]
DEM_CRS = "EPSG:32610"  # NAD83(2011) / UTM 10N is close enough to EPSG:32610 at this precision
# lon_min, lon_max, lat_min, lat_max : Cape Flattery to Columbia River mouth
REGION = (-125.2, -123.7, 46.2, 48.55)
CELL_M = 15.0  # mosaic cell size
SMOOTH_CELLS = 30  # box smoothing (cells) to ermove ripples before contouring
MIN_LINE_KM = 10.0  # drop short contour pieces (rocks, banks, estuary scraps)
# Line smoothing after tracing (like ArcGIS Smooth Line / PAEK): the contour is resampled
# every LINE_RESAMPLE_M and vertices are Gaussian-averaged along the line; features
# smaller than roughly SMOOTH_LINE_M are rounded off. 0 disables.
SMOOTH_LINE_M = 500.0
LINE_RESAMPLE_M = 25.0

# Keep only the open coast: drop anything inside the Strait of Juan de Fuca (east of
# the Cape) and the Columbia estuary.
KEEP_POLYGON_LONLAT = [
    (-125.2, 46.26),
    (-124.07, 46.26),
    (-124.07, 46.9),
    (-123.9, 46.9),
    (-123.9, 47.95),
    (-124.665, 47.95),
    (-124.665, 48.55),
    (-125.2, 48.55),
]


DEPTH_M = 20.0  # positive down
OUT_FILE = r"D:\CoraStations\contour_20m.gpkg"


def mosaic(bounds):
    """Mosaic all tiles intersecting bounds (xmin, ymin, xmax, ymax) onto a CELL_M grid."""
    xmin, ymin, xmax, ymax = bounds
    ncol = int(np.ceil((xmax - xmin) / CELL_M))
    nrow = int(np.ceil((ymax - ymin) / CELL_M))
    grid = np.full((nrow, ncol), np.nan, dtype="float32")
    # "(1)" files are duplicate downloads
    for tif in sorted(
        p for d in DEM_FOLDERS for p in d.glob("*.tif") if "(" not in p.name
    ):
        with rasterio.open(tif) as src:
            b = src.bounds
            ix0, iy0 = max(b.left, xmin), max(b.bottom, ymin)
            ix1, iy1 = min(b.right, xmax), min(b.top, ymax)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            # snap the overlap to the mosaic grid
            c0 = int(np.floor((ix0 - xmin) / CELL_M))
            c1 = int(np.ceil((ix1 - xmin) / CELL_M))
            r0 = int(np.floor((ymax - iy1) / CELL_M))
            r1 = int(np.ceil((ymax - iy0) / CELL_M))
            c1, r1 = min(c1, ncol), min(r1, nrow)
            win = from_bounds(
                xmin + c0 * CELL_M,
                ymax - r1 * CELL_M,
                xmin + c1 * CELL_M,
                ymax - r0 * CELL_M,
                src.transform,
            )
            print(f"  {tif.name}: cols {c0}-{c1}, rows {r0}-{r1}", flush=True)
            data = src.read(
                1,
                window=win,
                out_shape=(r1 - r0, c1 - c0),
                resampling=Resampling.average,
                masked=True,
                boundless=True,
            )
            vals = np.ma.filled(data.astype("float32"), np.nan)
            vals[vals < -1e30] = np.nan
            sub = grid[r0:r1, c0:c1]
            fill = np.isnan(sub) & ~np.isnan(vals)
            sub[fill] = vals[fill]
    return grid, xmin, ymax


def smooth(grid, n):
    """NaN-aware box filter; cells with no valid neighbours stay NaN."""
    if n <= 1:
        return grid
    valid = ~np.isnan(grid)
    v = np.where(valid, grid, 0.0)
    k = np.ones(n) / n

    def conv(a):
        a = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, a)
        return np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, a)

    w = conv(valid.astype("float32"))
    out = conv(v) / np.where(w > 0, w, np.nan)
    out[~valid] = np.nan  # never extend beyond where the DEM has data
    return out


def trace(grid, x0, y0, level):
    gen = contourpy.contour_generator(
        x=x0 + (np.arange(grid.shape[1]) + 0.5) * CELL_M,
        y=y0 - (np.arange(grid.shape[0]) + 0.5) * CELL_M,
        z=np.ma.masked_invalid(grid),
        line_type=contourpy.LineType.Separate,
    )
    return [LineString(l) for l in gen.lines(level) if len(l) > 2]


def smooth_line(line, tol_m):
    """Resample a line evenly and Gaussian-smooth its vertices; end points stay fixed."""
    if tol_m <= 0 or line.length < 3 * tol_m:
        return line
    n = max(int(line.length / LINE_RESAMPLE_M), 4)
    d = np.linspace(0, line.length, n)
    xy = np.array([line.interpolate(s).coords[0] for s in d])
    sigma = tol_m / 2 / (line.length / (n - 1))  # tolerance -> samples
    if line.is_ring:
        sm = gaussian_filter1d(xy, sigma, axis=0, mode="wrap")
    else:
        sm = gaussian_filter1d(xy, sigma, axis=0, mode="nearest")
        sm[0], sm[-1] = xy[0], xy[-1]
    return LineString(sm)


def build_contour(depth, out_file):
    """Write the continuous -depth contour (depth in m, positive down) to out_file."""
    to_utm = Transformer.from_crs("EPSG:4326", DEM_CRS, always_xy=True)
    lons = np.array([REGION[0], REGION[1], REGION[1], REGION[0]])
    lats = np.array([REGION[2], REGION[2], REGION[3], REGION[3]])
    xs, ys = to_utm.transform(lons, lats)
    bounds = (xs.min(), ys.min(), xs.max(), ys.max())

    print("Mosaicking DEM tiles...", flush=True)
    grid, x0, y0 = mosaic(bounds)
    print(
        f"Mosaic {grid.shape[1]} x {grid.shape[0]} cells, {np.isfinite(grid).mean():.1%} valid"
    )
    grid = smooth(grid, SMOOTH_CELLS)

    lines = [smooth_line(l, SMOOTH_LINE_M) for l in trace(grid, x0, y0, -depth)]
    keep = Polygon([to_utm.transform(lo, la) for lo, la in KEEP_POLYGON_LONLAT])
    out = []
    for ln in lines:
        if ln.is_ring:  # closed loops are lakes/ponds, not the coast
            continue
        for part in getattr(ln.intersection(keep), "geoms", [ln.intersection(keep)]):
            if isinstance(part, LineString) and part.length >= MIN_LINE_KM * 1000:
                out.append(part)
    if not out:
        raise SystemExit("No contour segments found; check DEM coverage and depth")

    gdf = gpd.GeoDataFrame(
        {"depth_m": depth, "length_km": [l.length / 1000 for l in out]},
        geometry=out,
        crs=DEM_CRS,
    ).to_crs("EPSG:4326")
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(out_file, layer="contour", driver="GPKG")
    print(
        f"Wrote {len(gdf)} contour segments ({gdf.length_km.sum():.0f} km) to {out_file}"
    )


if __name__ == "__main__":
    build_contour(DEPTH_M, OUT_FILE)
    print(f"Built contour for depth {DEPTH_M} m -> {OUT_FILE}")

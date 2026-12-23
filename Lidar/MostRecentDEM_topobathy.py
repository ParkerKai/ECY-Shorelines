"""Most-recent-lidar DEM mosaic with CoNED bathymetry patched in below the water line.

Same workflow as MostRecentDEM.py (newest valid scan wins at every pixel, per
county, inside the footprint), but lidar only images the land and the sea
surface, so the intertidal transition is patched with the USGS CoNED topobathy
DEMs (PugetSound, StraitJuanDeFuca, WestCoast; metres NAVD88).

The footprint is the shorezone region plus land below the 10 m contour of the
CoNED DEMs that connects to it without crossing the contour
(MostRecentDEM.build_footprint, which sets the contour parameters); saved as
<region>_footprint.gpkg.

Patching rule, per output pixel:
  * Lidar is "water" when it is at or below MHHW (nearest transect base point,
    transects.gpkg) and any of:
      - flat: elevation range below FLAT_TOL_M over a FLAT_WIN_M window, or
        below NEAR_FLAT_TOL_M while at least ABOVE_BED_M over CoNED (water that
        is tilted or lightly textured, sitting above the bed). The
        DTMs hydro-flatten the sea surface, and the water plane / mask often
        miss it, which otherwise leaves a strip of lidar water surface between
        the lidar beach and the DEM bathymetry;
      - at or below the local water level + a tolerance. The level is the
        elevation of the nearest flat water within FLAT_REACH_M (or the highest
        flat level within RAMP_M, if higher; exact), else
        the scan's water plane from BuildWaterMaskIndex.py (the tile's own
        plane inside the water_tiles polygons, else the scan plane) clamped to
        the local [MLLW, MHHW] band, + PLANE_TOL_M;
      - inside the scan's water mask and within MASK_TOL_M of that plane
        (only where no flat water is nearby).
    Lidar islands smaller than MAX_HOLE_AREA_M2 and at or below MHHW, enclosed
    by water or by missing lidar (wave crests, boats, scan-edge slivers),
    become water, as do lidar features narrower than THIN_M touching water.
  * Water pixels take CoNED where CoNED lies below the lidar water surface
    (+ PLANE_TOL_M), so the seam falls where the bed rises through the water
    surface; region pixels with no lidar take CoNED where it is at or below
    MHHW. Everything else keeps lidar, so lidar above MHHW is never replaced
    and the lidar/DEM seam lies in the intertidal.
  * The seam is feathered on the DEM side: the lidar - CoNED offset along the
    lidar edge (smoothed, ignoring offsets above FEATHER_MAX_M) is added to
    CoNED and tapered to zero FEATHER_M seaward. Lidar is never altered.
  * Scans absent from the mask GeoPackage (topobathy scans) have no plane, so
    only the flat test applies to them.
  * Where the CoNED DEMs overlap, the first in COARSE_DEMS order wins.
  * Blocks are processed with a HALO so the water tests and feathering do not
    change at block edges.

Outputs, in OUT_ROOT (same as MostRecentDEM.py):
  <region>_dem.tif            elevation (m NAVD88), nodata -9999
  <region>_scan_coverage.shp  polygons (scan, year, area_km2), on a ~COVERAGE_RES_M
                              grid, outlining the area supplied by each scan.
                              CoNED areas appear as scan='CoNED_<name>' with
                              year=0.
  <region>_hillshade.tif      gdal.DEMProcessing hillshade (uint8, nodata 0)

Run from a terminal (worker processes must import this module):
  python MostRecentDEM_topobathy.py
"""

import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import rasterio
import shapely
from osgeo import gdal, ogr
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.ops import transform as shp_transform

from BuildWaterMaskIndex import (
    LAND_SCAN_LAYER,
    OUT_GPKG as WATER_GPKG,
    TILE_MASK_LAYER,
    check_mask_coverage,
)
from MostRecentDEM import (
    GDAL_CACHE_MB,
    TILE,
    N_WORKERS,
    build_footprint,
    build_hillshade,
    build_scan_vrt,
    region_blocks,
    select_scans,
    snap_bounds,
)
from TransectShorelineChange import (
    REGIONS,
    TIDAL_DATUM_LAYER,
    TRANSECT_ROOT,
    load_uncertainty,
)
from TransectShorelineChangeContour import (
    NODATA,
    OUTPUT_CRS,
    VALID_Z_RANGE,
    load_region_geometry,
    load_tiles,
)

gdal.UseExceptions()

OUT_ROOT = Path(r"D:\Data\DEM\Lidar_MostRecentDEM_topobathy")
TMP_ROOT = Path(r"D:\temp\_mostrecent_topobathy_tmp")

# CoNED DEMs in priority order (first wins where they overlap): name -> tif glob
# patterns under CONED_ROOT.
CONED_ROOT = Path(r"D:\Data\DEM\Coned")
COARSE_DEMS = {
    "WestCoast": "WestCoast/*.tif",
    "StraitJuanDeFuca": "StraitJuanDeFuca/*.tif",
    "PugetSound": "PugetSound/*.tif",
}

# Tidal datum grid: nearest transect base is looked up every DATUM_STEP pixels.
DATUM_STEP = 16

# Water classification (m).
PLANE_TOL_M = 0.10
MASK_TOL_M = 0.30
FLAT_WIN_M = 2.0
FLAT_TOL_M = 0.01
NEAR_FLAT_TOL_M = 0.05
ABOVE_BED_M = 0.30
FLAT_REACH_M = 25.0
# Window (m) over which the highest nearby flat level sets the water level.
RAMP_M = 10.0
MAX_HOLE_AREA_M2 = 500.0
# Lidar features narrower than this, at or below MHHW and touching water, are water.
THIN_M = 1.0

# Seam feathering (m): offsets measured on lidar within EDGE_M of the patch,
# smoothed over SMOOTH_M, tapered to zero FEATHER_M into the CoNED patch.
EDGE_M = 1.5
SMOOTH_M = 5.0
FEATHER_M = 20.0
FEATHER_MAX_M = 1.0

# Halo (m) read around each block so the above are seamless across blocks.
HALO_M = FEATHER_M + SMOOTH_M + EDGE_M + FLAT_REACH_M + FLAT_WIN_M

# Approximate cell size (m) of the coverage polygons.
COVERAGE_RES_M = 1.0


def load_datum_points(region):
    """Transect base points with MLLW and MHHW (m NAVD88) for the intertidal band."""
    df = pyogrio.read_dataframe(
        TRANSECT_ROOT / region / "transects.gpkg",
        layer=TIDAL_DATUM_LAYER,
        columns=["MLLW_navd88_m", "MHHW_navd88_m"],
    )
    df = df.dropna(subset=["MLLW_navd88_m", "MHHW_navd88_m"])
    if df.crs is not None and df.crs.to_string() != OUTPUT_CRS:
        df = df.to_crs(OUTPUT_CRS)
    xy = np.column_stack([df.geometry.x, df.geometry.y])
    return (
        xy,
        df["MLLW_navd88_m"].to_numpy("float32"),
        df["MHHW_navd88_m"].to_numpy("float32"),
    )


def load_water(region_geom, scan_names):
    """Per-scan water polygons with plane elevations, plus the scan-level plane.

    Returns {scan: (wkb array, tile planes array, scan plane)}. Scans missing from
    the mask GeoPackage are left out and are never patched.
    """
    info = pyogrio.read_info(WATER_GPKG, layer=TILE_MASK_LAYER)
    crs = info["crs"]
    mask = region_geom
    if crs and crs != OUTPUT_CRS:
        to_layer = Transformer.from_crs(OUTPUT_CRS, crs, always_xy=True).transform
        mask = shp_transform(to_layer, region_geom)
    tiles = pyogrio.read_dataframe(
        WATER_GPKG,
        layer=TILE_MASK_LAYER,
        columns=["scan", "water_z"],
        bbox=tuple(mask.bounds),
    )
    if crs and crs != OUTPUT_CRS:
        tiles = tiles.to_crs(OUTPUT_CRS)
    scan_z = (
        pyogrio.read_dataframe(
            WATER_GPKG,
            layer=LAND_SCAN_LAYER,
            columns=["scan", "water_z"],
            read_geometry=False,
        )
        .drop_duplicates("scan")
        .set_index("scan")["water_z"]
    )
    out = {}
    for scan in scan_names:
        if scan not in scan_z.index:
            continue
        sub = tiles[tiles["scan"] == scan]
        out[scan] = (
            shapely.to_wkb(sub.geometry.values),
            sub["water_z"].to_numpy("float32"),
            float(scan_z[scan]),
        )
    return out


def build_dem_vrts(out_bounds, res, work):
    """Warped VRT of each CoNED DEM on the output grid, in priority order."""
    dems = []
    for name, pattern in COARSE_DEMS.items():
        files = sorted(CONED_ROOT.glob(pattern))
        if not files:
            print(f"  CoNED {name}: no files for {pattern}, skipped")
            continue
        src = work / f"coned_{name}_src.vrt"
        gdal.BuildVRT(str(src), [str(p) for p in files])
        warped = work / f"coned_{name}.vrt"
        gdal.Warp(
            str(warped),
            str(src),
            options=gdal.WarpOptions(
                format="VRT",
                dstSRS=OUTPUT_CRS,
                xRes=res,
                yRes=res,
                outputBounds=out_bounds,
                resampleAlg="bilinear",
                dstNodata=NODATA,
                outputType=gdal.GDT_Float32,
                warpOptions=["INIT_DEST=NO_DATA"],
            ),
        )
        dems.append({"name": name, "vrt": str(warped)})
    return dems


#################### Block worker ######################

_W = {}


def _init_worker(region_wkb, scans, water, dems, datums, out_bounds, res, k, shape):
    gdal.SetCacheMax(GDAL_CACHE_MB * 1024 * 1024)
    trees = []
    for s in scans:
        w = water.get(s["scan"])
        if w is None:
            trees.append(None)
            continue
        geoms = shapely.from_wkb(w[0])
        trees.append((shapely.STRtree(geoms), geoms, w[1], w[2]))
    xy, mllw, mhhw = datums
    _W.update(
        region=shapely.from_wkb(region_wkb),
        scans=scans,
        datasets=[gdal.Open(s["vrt"]) for s in scans],
        water=trees,
        dem_ds=[gdal.Open(d["vrt"]) for d in dems],
        tree=cKDTree(xy),
        mllw=mllw,
        mhhw=mhhw,
        left=out_bounds[0],
        top=out_bounds[3],
        res=res,
        k=k,
        height=shape[0],
        width=shape[1],
        halo=int(np.ceil(HALO_M / res)),
    )
    shapely.prepare(_W["region"])


def water_window(info, left, top, nh, nw, res):
    """Water-plane elevation of the mask polygons over a window (nan outside the mask)."""
    tree, geoms, planes, _ = info
    box = shapely.box(left, top - nh * res, left + nw * res, top)
    hit = tree.query(box, predicate="intersects")
    if len(hit) == 0:
        return np.full((nh, nw), np.nan, dtype="float32")
    return rasterize(
        [(geoms[i], float(planes[i])) for i in hit],
        out_shape=(nh, nw),
        transform=rasterio.transform.from_origin(left, top, res, res),
        fill=np.nan,
        dtype="float32",
    )


def datum_window(R0, C0, nh, nw):
    """Nearest-transect MLLW and MHHW over a window.

    Looked up once per DATUM_STEP cell of a grid shared by every block, so
    overlapping halos see identical values.
    """
    res = _W["res"]
    gr = (R0 + np.arange(nh)) // DATUM_STEP
    gc = (C0 + np.arange(nw)) // DATUM_STEP
    ur, ri = np.unique(gr, return_inverse=True)
    uc, ci = np.unique(gc, return_inverse=True)
    xs = _W["left"] + (uc + 0.5) * DATUM_STEP * res
    ys = _W["top"] - (ur + 0.5) * DATUM_STEP * res
    gx, gy = np.meshgrid(xs, ys)
    _, idx = _W["tree"].query(np.column_stack([gx.ravel(), gy.ravel()]))
    idx = idx.reshape(gx.shape)[np.ix_(ri, ci)]
    return _W["mllw"][idx], _W["mhhw"][idx]


def read_coned(R0, C0, nh, nw):
    """CoNED elevation (nan where none) and 1-based DEM index, priority order."""
    low, high = VALID_Z_RANGE
    dv = np.full((nh, nw), np.nan, dtype="float32")
    did = np.zeros((nh, nw), dtype="uint8")
    for j, ds in enumerate(_W["dem_ds"], start=1):
        z = ds.GetRasterBand(1).ReadAsArray(C0, R0, nw, nh)
        valid = np.isnan(dv) & (z != NODATA) & np.isfinite(z) & (z >= low) & (z <= high)
        dv[valid] = z[valid]
        did[valid] = j
    return dv, did


def odd_px(metres, res):
    return max(1, int(round(metres / res))) | 1


def classify_water(z, lid, level, in_mask, mllw, mhhw, D, res):
    """Lidar pixels that are sea surface rather than ground.

    Hydro-flattened water gives the exact local water level, so where flat water
    lies within FLAT_REACH_M it sets the level; the mask plane is only a
    fallback, being often tens of cm off. Water that is not perfectly flat
    (tilted or lightly textured) still counts when it is near-horizontal and
    sits at least ABOVE_BED_M over the CoNED bed.
    """
    f = odd_px(FLAT_WIN_M, res)
    zmax = ndimage.maximum_filter(np.where(lid, z, np.inf), size=f)
    zmin = ndimage.minimum_filter(np.where(lid, z, -np.inf), size=f)
    rng = zmax - zmin
    with np.errstate(invalid="ignore"):
        over_bed = (z - D) >= ABOVE_BED_M
    flat = (rng <= FLAT_TOL_M) | ((rng <= NEAR_FLAT_TOL_M) & over_bed)
    flat &= z <= mhhw + PLANE_TOL_M

    lvl = np.clip(level, mllw, mhhw)
    tol = np.full(z.shape, PLANE_TOL_M, dtype="float32")
    from_flat = np.zeros(z.shape, dtype=bool)
    if flat.any():
        dist, (ir, ic) = ndimage.distance_transform_edt(~flat, return_indices=True)
        from_flat = dist * res <= FLAT_REACH_M
        # Highest flat level close by, so ramps between two hydro-flattened
        # levels fall below it.
        near = ndimage.maximum_filter(
            np.where(flat, z, -np.inf), size=odd_px(RAMP_M, res)
        )
        lvl = np.where(from_flat, np.fmax(z[ir, ic], near), lvl)
        tol[from_flat] = NEAR_FLAT_TOL_M
    below = z <= lvl + tol
    masked = in_mask & ~from_flat & (z <= lvl + MASK_TOL_M)

    low = z <= mhhw + PLANE_TOL_M
    water = lid & low & (below | masked | flat)

    # Small lidar islands enclosed by water or by missing lidar (wave crests,
    # boats, slivers along scan edges) are water too.
    holes = ndimage.binary_fill_holes(water | ~lid) & lid & ~water
    if holes.any():
        lab, n = ndimage.label(holes)
        small = np.bincount(lab.ravel()) <= MAX_HOLE_AREA_M2 / res**2
        small[0] = False
        water |= small[lab] & low
    # So are thin lines of lidar left in the water, typically an older scan's
    # water surface showing through a no-data seam in a newer one.
    land = lid & ~water
    s = odd_px(THIN_M, res)
    thin = land & ~ndimage.binary_opening(land, structure=np.ones((s, s), bool))
    water |= thin & low & ndimage.binary_dilation(water | ~lid)
    return water


def feather_offset(z, D, patch, keep, res):
    """Offset to add to CoNED so it meets the lidar edge, tapering to 0 seaward."""
    dist_p = ndimage.distance_transform_edt(~patch)
    edge = keep & (dist_p * res <= EDGE_M)
    off = np.where(edge, z - D, 0.0)
    good = edge & (np.abs(off) <= FEATHER_MAX_M)
    if not good.any():
        return np.zeros_like(D)
    s = odd_px(SMOOTH_M, res)
    num = ndimage.uniform_filter(np.where(good, off, 0.0), size=s)
    den = ndimage.uniform_filter(good.astype("float64"), size=s)
    smooth = np.where(good, num / np.maximum(den, 1e-12), 0.0)
    dist, (ir, ic) = ndimage.distance_transform_edt(~good, return_indices=True)
    taper = np.clip(1.0 - dist * res / FEATHER_M, 0.0, 1.0)
    return (smooth[ir, ic] * taper).astype("float32")


def process_block(block):
    """Fill one output block newest scan first, then patch CoNED below the water line.

    Everything is computed over the block plus a halo, then cropped. Returns
    (row, col, dem, coarse ids, coarse row, coarse col); scan ids are
    1..n_scans and CoNED ids follow.
    """
    r0, c0, h, w = block
    res, k, m = _W["res"], _W["k"], _W["halo"]
    R0, C0 = max(0, r0 - m), max(0, c0 - m)
    R1, C1 = min(_W["height"], r0 + h + m), min(_W["width"], c0 + w + m)
    HH, WW = R1 - R0, C1 - C0
    left = _W["left"] + C0 * res
    top = _W["top"] - R0 * res
    piece = shapely.clip_by_rect(_W["region"], left, top - HH * res, left + WW * res, top)
    if piece.is_empty:
        return None
    region = rasterize(
        [piece],
        out_shape=(HH, WW),
        transform=rasterio.transform.from_origin(left, top, res, res),
        dtype="uint8",
    ).astype(bool)
    core = (slice(r0 - R0, r0 - R0 + h), slice(c0 - C0, c0 - C0 + w))
    if not region[core].any():
        return None

    need = region.copy()
    z = np.full((HH, WW), np.nan, dtype="float32")
    ids = np.zeros((HH, WW), dtype="uint8")
    level = np.full((HH, WW), np.nan, dtype="float32")
    in_mask = np.zeros((HH, WW), dtype=bool)
    low, high = VALID_Z_RANGE
    for i, (s, ds) in enumerate(zip(_W["scans"], _W["datasets"]), start=1):
        br0 = max(0, s["row_off"] - R0)
        bc0 = max(0, s["col_off"] - C0)
        br1 = min(HH, s["row_off"] + s["height"] - R0)
        bc1 = min(WW, s["col_off"] + s["width"] - C0)
        if br0 >= br1 or bc0 >= bc1 or not need[br0:br1, bc0:bc1].any():
            continue
        zr = ds.GetRasterBand(1).ReadAsArray(
            C0 + bc0 - s["col_off"], R0 + br0 - s["row_off"], bc1 - bc0, br1 - br0
        )
        zm = zr.astype("float64") * s["zscale"]
        ok = (
            need[br0:br1, bc0:bc1]
            & (zr != NODATA)
            & np.isfinite(zm)
            & (zm >= low)
            & (zm <= high)
        )
        if not ok.any():
            continue
        win = (slice(br0, br1), slice(bc0, bc1))
        z[win][ok] = zm[ok]
        ids[win][ok] = i
        need[win][ok] = False

        info = _W["water"][i - 1]
        if info is not None:
            poly = water_window(
                info, left + bc0 * res, top - br0 * res, br1 - br0, bc1 - bc0, res
            )
            inside = ~np.isnan(poly)
            p = np.where(inside, poly, np.float32(info[3]))
            level[win][ok] = p[ok]
            in_mask[win][ok] = inside[ok]
        if not need.any():
            break

    out = np.where(ids > 0, z, NODATA).astype("float32")
    if _W["dem_ds"]:
        lid = ids > 0
        D, did = read_coned(R0, C0, HH, WW)
        mllw, mhhw = datum_window(R0, C0, HH, WW)
        water = classify_water(z, lid, level, in_mask, mllw, mhhw, D, res)
        patch = (
            region
            & ~np.isnan(D)
            & (D <= mhhw)
            & ((water & (D <= z + PLANE_TOL_M)) | ~lid)
        )
        if patch.any():
            keep = lid & ~patch & ~np.isnan(D)
            adj = feather_offset(z, D, patch, keep, res) if keep.any() else 0.0
            out[patch] = (D + adj)[patch]
            ids[patch] = (len(_W["scans"]) + did)[patch]

    out, ids = out[core], ids[core]
    if not ids.any():
        return None
    fr = (k // 2 - r0) % k
    fc = (k // 2 - c0) % k
    return r0, c0, out, ids[fr::k, fc::k], (r0 + fr) // k, (c0 + fc) // k

#################### Outputs ######################


def polygonize_coverage(cov_tif, sources, work, out_shp):
    """Polygons (scan, year, area_km2) outlining where each source supplies the DEM."""
    src = gdal.Open(str(cov_tif))
    band = src.GetRasterBand(1)
    tmp_gpkg = work / "coverage.gpkg"
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(tmp_gpkg))
    layer = ds.CreateLayer("coverage", src.GetSpatialRef(), ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("src_id", ogr.OFTInteger))
    gdal.Polygonize(band, band.GetMaskBand(), layer, 0)
    ds = layer = band = src = None

    gdf = pyogrio.read_dataframe(tmp_gpkg, layer="coverage")
    ids = gdf["src_id"].to_numpy()
    gdf["scan"] = [sources[i - 1]["scan"] for i in ids]
    gdf["year"] = [sources[i - 1]["year"] for i in ids]
    gdf = gdf.drop(columns="src_id").dissolve(by=["scan", "year"], as_index=False)
    gdf["area_km2"] = gdf.geometry.area / 1e6
    gdf = gdf.sort_values("year", ignore_index=True)
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        out_shp.with_suffix(ext).unlink(missing_ok=True)
    pyogrio.write_dataframe(gdf, out_shp, driver="ESRI Shapefile")
    return gdf


#################### Per-region driver ######################


def coned_footprint_sources(work):
    """Per-product CoNED VRTs, lowest priority first so higher priority overwrites."""
    srcs = []
    for name, pattern in reversed(list(COARSE_DEMS.items())):
        files = sorted(p for p in CONED_ROOT.glob(pattern) if " (" not in p.name)
        if files:
            vrt = work / f"coned_{name}_footprint.vrt"
            gdal.BuildVRT(str(vrt), [str(p) for p in files])
            srcs.append(str(vrt))
    return srcs


def process_region(region, tiles, flagged):
    print(f"\n=== {region} ===")
    started = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    fp_work = TMP_ROOT / f"{region}_footprint"
    shutil.rmtree(fp_work, ignore_errors=True)
    fp_work.mkdir(parents=True, exist_ok=True)
    try:
        region_geom = build_footprint(
            region, load_region_geometry(region), coned_footprint_sources(fp_work)
        )
    finally:
        shutil.rmtree(fp_work, ignore_errors=True)
    pyogrio.write_dataframe(
        gpd.GeoDataFrame(geometry=[region_geom], crs=OUTPUT_CRS),
        OUT_ROOT / f"{region}_footprint.gpkg",
        driver="GPKG",
    )
    scans = select_scans(region_geom, tiles, flagged)
    print(f"  {len(scans)} scans intersect the footprint")
    if not scans:
        return
    check_mask_coverage([s["scan"] for s in scans])
    water = load_water(region_geom, [s["scan"] for s in scans])
    print(f"  water mask for {len(water)}/{len(scans)} scans")

    res = min(s["res"] for s in scans)
    out_bounds = snap_bounds(region_geom.bounds, res)
    width = int(round((out_bounds[2] - out_bounds[0]) / res))
    height = int(round((out_bounds[3] - out_bounds[1]) / res))
    k = max(1, int(round(COVERAGE_RES_M / res)))
    datums = load_datum_points(region)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    dem_path = OUT_ROOT / f"{region}_dem.tif"
    coverage_path = OUT_ROOT / f"{region}_scan_coverage.shp"
    hillshade_path = OUT_ROOT / f"{region}_hillshade.tif"
    for p in (dem_path, hillshade_path):
        p.unlink(missing_ok=True)

    work = TMP_ROOT / region
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        vrts = [
            {**build_scan_vrt(s, res, out_bounds, work), "scan": s["scan"]}
            for s in scans
        ]
        dems = build_dem_vrts(out_bounds, res, work)
        sources = scans + [
            {"scan": f"CoNED_{d['name']}", "year": 0} for d in dems
        ]
        if len(sources) > 255:
            raise ValueError("more than 255 sources; widen the id dtype")
        blocks, n_all = region_blocks(region_geom, width, height, out_bounds, res)
        print(
            f"  grid {width}x{height} at {res:.3f} m; "
            f"{len(blocks)}/{n_all} blocks touch the shorezone"
        )

        cov_tif = work / "coverage.tif"
        cov_profile = dict(
            driver="GTiff",
            width=-(-width // k),
            height=-(-height // k),
            count=1,
            dtype="uint8",
            nodata=0,
            crs=OUTPUT_CRS,
            transform=rasterio.transform.from_origin(
                out_bounds[0], out_bounds[3], k * res, k * res
            ),
            tiled=True,
            blockxsize=TILE,
            blockysize=TILE,
            BIGTIFF="YES",
            sparse_ok=True,
        )
        profile = dict(
            driver="GTiff",
            width=width,
            height=height,
            count=1,
            dtype="float32",
            nodata=NODATA,
            crs=OUTPUT_CRS,
            transform=rasterio.transform.from_origin(
                out_bounds[0], out_bounds[3], res, res
            ),
            tiled=True,
            blockxsize=TILE,
            blockysize=TILE,
            compress="deflate",
            predictor=3,
            BIGTIFF="YES",
            sparse_ok=True,
            num_threads="ALL_CPUS",
        )
        done = 0
        with (
            rasterio.open(dem_path, "w", **profile) as dst,
            rasterio.open(cov_tif, "w", **cov_profile) as cov_dst,
            ProcessPoolExecutor(
                max_workers=N_WORKERS,
                initializer=_init_worker,
                initargs=(
                    shapely.to_wkb(region_geom),
                    vrts,
                    water,
                    dems,
                    datums,
                    out_bounds,
                    res,
                    k,
                    (height, width),
                ),
            ) as pool,
        ):
            todo = iter(blocks)
            running = set()
            while True:
                while len(running) < 2 * N_WORKERS:
                    b = next(todo, None)
                    if b is None:
                        break
                    running.add(pool.submit(process_block, b))
                if not running:
                    break
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for f in finished:
                    out = f.result()
                    done += 1
                    if out is not None:
                        r0, c0, arr, cids, cr, cc = out
                        dst.write(
                            arr, 1, window=Window(c0, r0, arr.shape[1], arr.shape[0])
                        )
                        cov_dst.write(
                            cids, 1, window=Window(cc, cr, cids.shape[1], cids.shape[0])
                        )
                    if done % 100 == 0 or done == len(blocks):
                        print(
                            f"  {done}/{len(blocks)} blocks "
                            f"({time.time() - started:.0f} s)"
                        )

        t = time.time()
        cov = polygonize_coverage(cov_tif, sources, work, coverage_path)
        print(f"  coverage polygons {time.time() - t:.0f} s")
        for _, row in cov.iterrows():
            print(f"  {row['scan']} ({row['year']}): {row['area_km2']:.2f} km2")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    t = time.time()
    build_hillshade(dem_path, hillshade_path)
    print(f"  hillshade {time.time() - t:.0f} s")
    print(
        f"  wrote {dem_path.name}, {coverage_path.name}, {hillshade_path.name} "
        f"({time.time() - started:.0f} s)"
    )


#################### Main ######################


if __name__ == "__main__":
    uncertainty, _ = load_uncertainty()
    flagged = set(uncertainty.index[uncertainty["flag_drop"]])
    tiles = load_tiles()
    print(f"{len(tiles)} tiles")
    for region in REGIONS:
        try:
            process_region(region, tiles, flagged)
        except Exception as exc:
            print(f"=== {region} FAILED: {exc!r}")

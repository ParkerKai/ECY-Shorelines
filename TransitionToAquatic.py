"""Transition-to-aquatic shorelines (MHHW, OHW and their sea-level-rise futures), per county.

For each county the most-recent-lidar DEM (DEM_ROOT / <region>_dem.tif from
Lidar/MostRecentDEM.py, metres NAVD88) is averaged to DEM_RES_M, cut to the analysis
extent (plus a margin), converted to a residual against the interpolated MHHW datum surface exactly as in
TransectShorelineChangeContour.py, and contoured at:

  mhhw         0                        (MHHW)
  ohw          OHW_OFFSET_FT            (OHW = MHHW + 1.5 ft)
  future_mhhw  SLR(x, y)                   (MHHW + SLR)
  future_ohw   OHW_OFFSET_FT + SLR(x, y)   (MHHW + 1.5 ft + SLR)

SLR varies along the coast: the segment values for SLR_SCENARIO and SLR_YEAR (see
SLRLoader.py) are interpolated (IDW) into a surface that is subtracted from the MHHW
residual, and the future lines are contoured from that second residual.

The analysis extent is the barrier region plus all low ground connected to it (a coarse
screen of the county DEM below the future OHW level plus SCREEN_MARGIN_M), buffered by
the jurisdiction distance and DEM_MARGIN_M, limited to the DEM coverage and the
OpenWater polygons, and clipped to the county boundary, so the zones are bounded by
elevation rather than the barrier region. "County" below means this extent.

Contour pieces shorter than MIN_CONTOUR_LEN_M are dropped. Line layers keep only the
pieces on the edge of their own zone polygon (within 2 DEM cells), so lines not
connected to the OpenWater polygons are removed. Each county is written to
its own GeoPackage, OUT_DIR / <region>_TransitionToAquatic.gpkg, with one line layer per
line type, plus slr_used: points every SLR_OUTPUT_SPACING_M along the current MHHW line
with the SLR (ft and m) applied there and the MHHW and OHW datums (NAVD88, ft and m)
of the nearest transect. Polygon layers (clipped to the county, pieces
under MIN_POLY_AREA_M2 dropped):

  <line>_zone                  strip between each line and the edge of the OpenWater
                               polygons (WSubClass = OpenWater), seaward of the line
  change_ohw                   future_ohw_zone minus ohw_zone: the part of the future
                               OHW zone landward of the current OHW line
  current_shoreline_jurisdiction  ohw_zone buffered by 200 ft, minus the OpenWater
                               polygons (so it runs from 200 ft landward of the OHW
                               line to the landward edge of the surface water)
  future_shoreline_jurisdiction   the same from future_ohw_zone
  change_shoreline_jurisdiction   future minus current jurisdiction (between the
                               landward edges of the current and future jurisdictions)

Seaward pieces are kept only where they touch the OpenWater edge, so low ground
enclosed by the contour is not included. Where the DEM has no data a piece is
treated as seaward: the zones are built from contours of copies of the residuals
with gaps inside the extent filled with FILL_RESID_M, so the contours close around
lidar gaps (the line layers use the unfilled residuals).

Requires the datum surface from TransectShorelineChangeContour.py (it is rebuilt from
the transect bases if missing). Run from a terminal.
"""

import shutil
import sys
import time
from pathlib import Path

# SLRLoader and the TransectShorelineChange* modules live in the repo's Lidar folder.
# Search upward from this file (or the working directory) so the script can be moved.
_LIDAR_FALLBACK = Path(r"C:\Users\kaip461\GitHub\ECY-Shorelines\Lidar")
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _base in (_here, *_here.parents):
    if (_base / "Lidar" / "SLRLoader.py").exists():
        _LIDAR_FALLBACK = _base / "Lidar"
        break
    if (_base / "SLRLoader.py").exists():
        _LIDAR_FALLBACK = _base
        break
if str(_LIDAR_FALLBACK) not in sys.path:
    sys.path.insert(0, str(_LIDAR_FALLBACK))

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from osgeo import gdal, ogr
from rasterio import features
from rasterio.windows import Window


from SLRLoader import load_slr_segments, slr_sample_points
from TransectShorelineChange import CROSSING_DATUM, REGIONS, TRANSECT_ROOT
from TransectShorelineChangeContour import (
    MIN_CONTOUR_LEN_M,
    NODATA,
    OUTPUT_CRS,
    REGION_GPKG_NAME,
    TMP_ROOT,
    VALID_Z_RANGE,
    build_datum_surface,
    datum_interpolator,
    load_region_geometry,
    load_transects,
    remove_gpkg,
    shoreline_paths,
    to_datum_residual,
)

gdal.UseExceptions()

# Most-recent-lidar DEMs from Lidar/MostRecentDEM.py: <region>_dem.tif, metres NAVD88.
DEM_ROOT = Path(r"D:\Data\DEM\Lidar_MostRecentDEM")
DEM_RES_M = 1.0
# Residual (m) given to DEM gaps inside the analysis extent when building the zones,
# so gaps count as seaward and the contours close around them.
FILL_RESID_M = -10.0
FILL_CHUNK = 4096
OPENWATER_SHP = Path(r"N:\SEA\Kai\Data\Gis_General\VisibleSurfaceWater_OpenWater.shp")
OPENWATER_CLASS = "OpenWater"
OUT_DIR = Path(r"D:\Data\SLR_Atlas\TransitionToAquatic")

FT_TO_M = 0.3048
OHW_OFFSET_FT = 1.5
JURISDICTION_BUFFER_M = 200 * FT_TO_M
# The DEM is cut this far beyond the analysis extent so contours cross its edge.
DEM_MARGIN_M = 100.0
MIN_POLY_AREA_M2 = 100.0

# The analysis extent is the barrier region plus all low ground connected to it:
# cells of a coarse (minimum-resampled) copy of the county DEM below the future OHW
# level plus SCREEN_MARGIN_M, buffered by the jurisdiction distance and DEM_MARGIN_M
# and limited to the DEM coverage (holes filled) and the OpenWater polygons.
COUNTY_LAYER = "county_boundary"
SCREEN_RES_M = 20.0
SCREEN_MARGIN_M = 1.0

# Sheet of the SLR workbook (e.g. "Low", "Intermediate", "High") and target year.
SLR_SCENARIO = "Intermediate"
SLR_YEAR = 2100
SLR_SAMPLE_SPACING_M = 1000.0
# Spacing of the points in the slr_used output layer along the MHHW line.
SLR_OUTPUT_SPACING_M = 250.0

# layer name -> (surface, contour level in m relative to MHHW or MHHW + SLR)
LEVELS_M = {
    "mhhw": ("current", 0.0),
    "ohw": ("current", OHW_OFFSET_FT * FT_TO_M),
    "future_mhhw": ("future", 0.0),
    "future_ohw": ("future", OHW_OFFSET_FT * FT_TO_M),
}


def clamped(interp):
    """Interpolator that holds edge values beyond its grid instead of extrapolating."""
    lo = [g[0] for g in interp.grid]
    hi = [g[-1] for g in interp.grid]
    return lambda pts: interp(np.clip(pts, lo, hi))


def load_county_boundary(region):
    gdf = pyogrio.read_dataframe(
        TRANSECT_ROOT / region / REGION_GPKG_NAME, layer=COUNTY_LAYER
    ).to_crs(OUTPUT_CRS)
    return shapely.make_valid(gdf.geometry.union_all())


def county_dem_path(region):
    path = DEM_ROOT / f"{region}_dem.tif"
    if not path.exists():
        raise FileNotFoundError(f"no DEM for {region}: {path}")
    return path


def polygonize(mask, transform):
    shapes = features.shapes(mask.astype("uint8"), mask=mask, transform=transform)
    return np.array([shapely.geometry.shape(g) for g, _ in shapes], dtype=object)


def analysis_extent(region, barrier, src_dem, mhhw_interp, slr_interp, work):
    """Barrier region plus the low ground connected to it, within the county boundary."""
    county = load_county_boundary(region)
    screen = work / "screen_dem.tif"
    gdal.Warp(
        str(screen),
        str(src_dem),
        options=gdal.WarpOptions(
            format="GTiff",
            dstSRS=OUTPUT_CRS,
            xRes=SCREEN_RES_M,
            yRes=SCREEN_RES_M,
            targetAlignedPixels=True,
            resampleAlg="min",
            dstNodata=NODATA,
            outputType=gdal.GDT_Float32,
            warpMemoryLimit=1024,
            multithread=True,
            creationOptions=["TILED=YES", "COMPRESS=DEFLATE"],
        ),
    )
    with rasterio.open(screen) as src:
        z = src.read(1).astype("float64")
        transform = src.transform

    ok = (z != NODATA) & np.isfinite(z) & (z >= VALID_Z_RANGE[0]) & (z <= VALID_Z_RANGE[1])
    r, c = np.nonzero(ok)
    xs = transform.c + (c + 0.5) * transform.a
    ys = transform.f + (r + 0.5) * transform.e
    pts = np.column_stack([ys, xs])
    resid = z[r, c] - mhhw_interp(pts) - slr_interp(pts)
    low = np.zeros(z.shape, dtype=bool)
    low[r, c] = resid <= LEVELS_M["future_ohw"][1] + SCREEN_MARGIN_M

    polys = polygonize(low, transform)
    keep = polys[shapely.intersects(polys, barrier)] if len(polys) else polys
    low_ground = shapely.union_all(keep) if len(keep) else shapely.Polygon()
    low_ground = shapely.buffer(low_ground, JURISDICTION_BUFFER_M + DEM_MARGIN_M)

    # Outside the DEM, no-data faces would count as seaward, so the low ground is kept
    # to the DEM coverage (holes, e.g. rivers, filled) plus the OpenWater polygons.
    cov = polygonize(ok, transform)
    if len(cov):
        cov = shapely.polygons(shapely.get_exterior_ring(cov))
    # Pulled in by a screen cell so the extent edge never leaves a band of no-data,
    # which the zones would otherwise treat as seaward.
    coverage = shapely.buffer(shapely.union_all(cov), -SCREEN_RES_M)
    water = load_openwater(county)
    if water is not None:
        coverage = shapely.union(coverage, water)
    low_ground = shapely.intersection(low_ground, coverage)

    extent = shapely.make_valid(
        shapely.intersection(shapely.union(barrier, low_ground), county)
    )
    print(
        f"  analysis extent: {extent.area / 1e6:.1f} km2 "
        f"(barrier region {barrier.area / 1e6:.1f} km2)"
    )
    return extent


def filled_copy(src_path, dst_path, extent):
    """Copy of a residual raster with no-data inside the extent set to FILL_RESID_M.

    Lidar has gaps (water, voids) where contours stop, letting a seaward face merge
    with the land behind it. Filling the gaps as seaward closes the contours around them.
    """
    shutil.copy(src_path, dst_path)
    shapely.prepare(extent)
    with rasterio.open(dst_path, "r+") as dst:
        for row in range(0, dst.height, FILL_CHUNK):
            for col in range(0, dst.width, FILL_CHUNK):
                win = Window(
                    col, row, min(FILL_CHUNK, dst.width - col), min(FILL_CHUNK, dst.height - row)
                )
                if not shapely.intersects(extent, shapely.box(*dst.window_bounds(win))):
                    continue
                z = dst.read(1, window=win)
                gap = z == NODATA
                if gap.any():
                    z[gap] = FILL_RESID_M
                    dst.write(z, 1, window=win)


def contour_set(paths, work, tag):
    """Contours of the current and future residual rasters, pieces under MIN_CONTOUR_LEN_M dropped."""
    contours = []
    for surface, dem in paths.items():
        levels = sorted({lv for s, lv in LEVELS_M.values() if s == surface})
        found = contour_levels(dem, work / f"contour_{tag}_{surface}.gpkg", levels)
        contours.append(found.assign(surface=surface))
    contours = pd.concat(contours, ignore_index=True)
    contours = gpd.GeoDataFrame(contours, geometry="geometry", crs=OUTPUT_CRS)
    return contours[contours.geometry.length >= MIN_CONTOUR_LEN_M]


def contour_levels(dem_path, tmp_gpkg, levels):
    src = gdal.Open(str(dem_path))
    band = src.GetRasterBand(1)
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(str(tmp_gpkg))
    layer = ds.CreateLayer("contour", src.GetSpatialRef(), ogr.wkbLineString)
    layer.CreateField(ogr.FieldDefn("contour_id", ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn("level", ogr.OFTReal))
    gdal.ContourGenerateEx(
        band,
        layer,
        options=[
            "FIXED_LEVELS=" + ",".join(f"{v:.6f}" for v in levels),
            f"NODATA={NODATA}",
            "ID_FIELD=0",
            "ELEV_FIELD=1",
        ],
    )
    ds = None
    src = None
    return pyogrio.read_dataframe(tmp_gpkg, layer="contour")


def cut_county_dem(src_dem, geom, work, dem_path):
    """County DEM cut to geom (plus DEM_MARGIN_M), averaged to DEM_RES_M."""
    cut = work / "cutline.gpkg"
    gpd.GeoDataFrame(geometry=[geom.buffer(DEM_MARGIN_M)], crs=OUTPUT_CRS).to_file(
        cut, driver="GPKG"
    )
    gdal.Warp(
        str(dem_path),
        str(src_dem),
        options=gdal.WarpOptions(
            format="GTiff",
            dstSRS=OUTPUT_CRS,
            xRes=DEM_RES_M,
            yRes=DEM_RES_M,
            targetAlignedPixels=True,
            cutlineDSName=str(cut),
            cropToCutline=True,
            resampleAlg="average",
            dstNodata=NODATA,
            outputType=gdal.GDT_Float32,
            warpMemoryLimit=1024,
            multithread=True,
            creationOptions=[
                "TILED=YES",
                "COMPRESS=DEFLATE",
                "SPARSE_OK=TRUE",
                "BIGTIFF=YES",
            ],
        ),
    )


def load_openwater(county):
    info = pyogrio.read_info(OPENWATER_SHP)
    field = next(f for f in info["fields"] if "subc" in f.lower())
    bbox = tuple(
        gpd.GeoSeries([county.buffer(1000)], crs=OUTPUT_CRS).to_crs(info["crs"]).total_bounds
    )
    gdf = pyogrio.read_dataframe(
        OPENWATER_SHP, bbox=bbox, where=f"{field} = '{OPENWATER_CLASS}'"
    ).to_crs(OUTPUT_CRS)
    if gdf.empty:
        return None
    water = shapely.make_valid(gdf.geometry.union_all())
    water = shapely.intersection(water, county)
    return None if water.is_empty else water


def sample(path, points):
    xy = shapely.get_coordinates(points)
    with rasterio.open(path) as src:
        return np.array([v[0] for v in src.sample(map(tuple, xy))], dtype=float)


def faces(lines, county, extra=None):
    """Faces of the arrangement of lines, the county edge and optional extra edges."""
    parts = [shapely.get_parts(shapely.boundary(county))]
    parts += [shapely.get_parts(g) for g in lines]
    if extra is not None:
        parts.append(shapely.get_parts(extra))
    edges = shapely.union_all(np.concatenate(parts))
    polys = shapely.get_parts(shapely.polygonize(shapely.get_parts(edges)))
    inside = shapely.contains(county, shapely.point_on_surface(polys))
    return polys[inside]


def line_geoms(contours, surface, level):
    sel = contours[
        (contours["surface"] == surface) & np.isclose(contours["level"], level, atol=1e-4)
    ]
    return sel.geometry.to_numpy()


def seaward_to_openwater(lines, residual_path, level, county, water):
    """Faces below the level that share an edge with the OpenWater polygons."""
    polys = faces(lines, county, shapely.boundary(water))
    if len(polys) == 0:
        return []
    pts = shapely.point_on_surface(polys)
    z = sample(residual_path, pts)
    seaward = (z < level) | np.isclose(z, NODATA)
    seaward &= ~shapely.contains(water, pts)
    wb = shapely.boundary(water)
    shapely.prepare(wb)
    keep = [
        p
        for p, s in zip(polys, seaward)
        if s and shapely.intersection(shapely.boundary(p), wb).length > 1.0
    ]
    return keep


def zone_buffer(zone, water, county):
    """Zone polygons buffered by the jurisdiction distance, minus OpenWater, in the county.

    Buffering the zone (rather than the line) gives a continuous strip; removing the
    OpenWater polygons puts the seaward edge on the landward edge of the surface water.
    """
    if not len(zone):
        return shapely.Polygon()
    merged = shapely.union_all(np.array(zone, dtype=object))
    buf = shapely.buffer(merged, JURISDICTION_BUFFER_M, quad_segs=8)
    buf = shapely.union_all([buf, merged])
    if water is not None:
        buf = shapely.difference(buf, water)
    return shapely.intersection(buf, county)


def jurisdictions(ohw_zone, future_ohw_zone, water, county):
    """Current, future and change (landward edge of current to that of future) zones."""
    current = zone_buffer(ohw_zone, water, county)
    future = zone_buffer(future_ohw_zone, water, county)
    change = shapely.difference(future, current)
    return current, future, change


def explode(geoms):
    geoms = shapely.union_all(np.array(geoms, dtype=object)) if len(geoms) else None
    if geoms is None or geoms.is_empty:
        return []
    parts = [
        p
        for p in shapely.get_parts(shapely.make_valid(geoms))
        if p.geom_type == "Polygon" and p.area >= MIN_POLY_AREA_M2
    ]
    return parts


def write_polygons(region, name, geoms, surface_future, out_path):
    parts = explode(geoms)
    gdf = gpd.GeoDataFrame(
        {
            "region": region,
            "datum": CROSSING_DATUM,
            "polygon": name,
            "slr_scenario": SLR_SCENARIO if surface_future else "",
            "slr_year": SLR_YEAR if surface_future else 0,
            "area_m2": [p.area for p in parts],
        },
        geometry=parts,
        crs=OUTPUT_CRS,
    )
    pyogrio.write_dataframe(
        gdf, out_path, layer=name, driver="GPKG", append=out_path.exists()
    )
    print(f"  {name}: {len(gdf)} polygons ({gdf['area_m2'].sum() / 1e6:.2f} km2)")


def write_polygon_layers(region, contours, residual_paths, county, local_path):
    water = load_openwater(county)
    zones = {}
    for name, (surface, level) in LEVELS_M.items():
        if water is None:
            print(f"  {name}_zone: no OpenWater in county")
            zones[name] = []
            continue
        zones[name] = seaward_to_openwater(
            line_geoms(contours, surface, level),
            residual_paths[surface],
            level,
            county,
            water,
        )
        write_polygons(
            region, f"{name}_zone", zones[name], surface == "future", local_path
        )

    # Part of the future OHW zone beyond the current one, so it is connected to the
    # OpenWater edge by construction.
    if len(zones["future_ohw"]):
        future = shapely.union_all(np.array(zones["future_ohw"], dtype=object))
        if len(zones["ohw"]):
            future = shapely.difference(
                future, shapely.union_all(np.array(zones["ohw"], dtype=object))
            )
        write_polygons(region, "change_ohw", [future], True, local_path)
    juris = jurisdictions(zones["ohw"], zones["future_ohw"], water, county)
    write_polygons(region, "current_shoreline_jurisdiction", [juris[0]], False, local_path)
    write_polygons(region, "future_shoreline_jurisdiction", [juris[1]], True, local_path)
    write_polygons(region, "change_shoreline_jurisdiction", [juris[2]], True, local_path)
    return zones


def trim_to_zones(contours, zones):
    """Line pieces on the edge of their own zone; lines not connected to the water drop out."""
    keep = []
    for (surface, level), name in zip(LEVELS_M.values(), LEVELS_M):
        sel = contours[
            (contours["surface"] == surface) & np.isclose(contours["level"], level, atol=1e-4)
        ]
        parts = explode(zones.get(name, []))
        if sel.empty or not parts:
            continue
        trimmed = sel.explode(index_parts=False).reset_index(drop=True)
        trimmed["geometry"] = trim_lines(trimmed.geometry.to_numpy(), parts)
        keep.append(trimmed[~trimmed.geometry.is_empty])
    return pd.concat(keep, ignore_index=True) if keep else contours.iloc[:0]


def trim_lines(lines, zone_parts, tol=2 * DEM_RES_M):
    """Keep the segments of each line whose midpoint is within tol of the zone edge.

    Segment tests are much faster than intersecting with a buffer of the (very
    detailed) zone edge.
    """
    def segments(geoms):
        xy, idx = shapely.get_coordinates(geoms, return_index=True)
        ok = idx[1:] == idx[:-1]
        return xy[:-1][ok], xy[1:][ok], idx[:-1][ok]

    edge = shapely.get_parts(shapely.boundary(np.array(zone_parts, dtype=object)))
    a, b, _ = segments(edge)
    tree = shapely.STRtree(shapely.linestrings(np.stack([a, b], axis=1)))
    p, q, idx = segments(lines)
    mids = shapely.points((p + q) / 2)
    hit = np.zeros(len(mids), dtype=bool)
    hit[tree.query(mids, predicate="dwithin", distance=tol)[0]] = True
    out = [shapely.LineString() for _ in lines]
    kept = np.nonzero(hit)[0]
    for i in np.unique(idx[kept]):
        sel = kept[idx[kept] == i]
        segs = shapely.linestrings(np.stack([p[sel], q[sel]], axis=1))
        out[i] = shapely.line_merge(shapely.multilinestrings(segs))
    return np.array(out, dtype=object)


def replace_gpkg(src, dst):
    """Delete dst (and its sidecars), copy src over it and check the layers match."""
    try:
        remove_gpkg(dst)
    except PermissionError as exc:
        raise RuntimeError(f"cannot delete {dst}; is it open in QGIS/ArcGIS?") from exc
    leftovers = [
        p
        for s in ("", "-wal", "-shm", "-journal")
        if (p := Path(str(dst) + s)).exists()
    ]
    if leftovers:
        raise RuntimeError(f"old GeoPackage files remain: {leftovers}")
    shutil.copy(src, dst)
    expected = sorted(pyogrio.list_layers(src)[:, 0])
    written = sorted(pyogrio.list_layers(dst)[:, 0])
    if written != expected:
        raise RuntimeError(f"{dst} layers {written} != {expected}")
    print(f"  layers: {', '.join(written)}")


def process_region(region, slr_segments):
    print(f"\n=== {region} ===")
    started = time.time()
    barrier = load_region_geometry(region)

    paths = shoreline_paths(region)
    bases, _ = load_transects(region)
    if not paths["datum_surface"].exists():
        build_datum_surface(bases, barrier.bounds, paths["datum_surface"])
    mhhw_interp = clamped(datum_interpolator(paths["datum_surface"]))

    work = TMP_ROOT / region / "aquatic"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        src_dem = county_dem_path(region)
        slr_path = work / "slr_surface.tif"
        build_datum_surface(
            slr_sample_points(slr_segments, SLR_SAMPLE_SPACING_M),
            load_county_boundary(region).bounds,
            slr_path,
        )
        slr_interp = clamped(datum_interpolator(slr_path))
        county = analysis_extent(region, barrier, src_dem, mhhw_interp, slr_interp, work)
        # The residual overwrites the DEM, so the county DEM is a working copy.
        dem_path = work / "dem.tif"
        cut_county_dem(src_dem, county, work, dem_path)
        # Copy before the residual overwrites the DEM; the future residual is
        # the MHHW residual minus the SLR surface.
        future_path = work / "future_dem.tif"
        valid = to_datum_residual(dem_path, 1.0, mhhw_interp)
        if valid == 0:
            print("  no valid DEM pixels, skipped")
            return
        shutil.copy(dem_path, future_path)
        to_datum_residual(future_path, 1.0, slr_interp)

        paths_res = {"current": dem_path, "future": future_path}
        contours = contour_set(paths_res, work, "lines")
        # The zones use contours of gap-filled residuals so they cannot leak through gaps.
        filled = {s: work / f"{s}_filled.tif" for s in paths_res}
        for s, p in paths_res.items():
            filled_copy(p, filled[s], county)
        face_contours = contour_set(filled, work, "faces")
        out_path = OUT_DIR / f"{region}_TransitionToAquatic.gpkg"
        # SQLite locking is unreliable on network shares, so the GeoPackage is
        # built locally and copied to OUT_DIR once complete.
        local_path = work / out_path.name
        remove_gpkg(local_path)
        clipped = contours.copy()
        clipped["geometry"] = shapely.intersection(contours.geometry.to_numpy(), county)
        clipped = clipped[~clipped.geometry.is_empty]
        zones = write_polygon_layers(region, face_contours, filled, county, local_path)
        clipped = trim_to_zones(clipped, zones)
        write_layers(region, clipped, local_path)
        write_slr_used(clipped, slr_interp, slr_segments, bases, local_path)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        replace_gpkg(local_path, out_path)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"Wrote {out_path} ({time.time() - started:.0f} s)")


def write_layers(region, contours, out_path):
    for name, (surface, level) in LEVELS_M.items():
        sel = contours[
            (contours["surface"] == surface)
            & np.isclose(contours["level"], level, atol=1e-4)
        ]
        gdf = gpd.GeoDataFrame(
            {
                "region": region,
                "datum": CROSSING_DATUM,
                "line": name,
                "level_m_above_mhhw": level,
                "slr_scenario": SLR_SCENARIO if surface == "future" else "",
                "slr_year": SLR_YEAR if surface == "future" else 0,
                "length_m": sel.geometry.length.to_numpy(),
            },
            geometry=sel.geometry.to_numpy(),
            crs=OUTPUT_CRS,
        )
        pyogrio.write_dataframe(
            gdf, out_path, layer=name, driver="GPKG", append=out_path.exists()
        )
        print(f"  {name}: {len(gdf)} lines ({gdf['length_m'].sum() / 1e3:.1f} km)")


def write_slr_used(contours, slr_interp, slr_segments, bases, out_path):
    """Layer slr_used: points along the current MHHW line with the SLR applied there.

    MHHW and OHW (MHHW + OHW_OFFSET_FT) relative to NAVD88 are taken from the
    nearest transect base with an MHHW value.
    """
    lines = contours[
        (contours["surface"] == "current") & np.isclose(contours["level"], 0.0, atol=1e-4)
    ].geometry
    geoms = []
    for line in lines:
        for part in shapely.get_parts(line):
            n = max(2, int(np.ceil(part.length / SLR_OUTPUT_SPACING_M)) + 1)
            geoms.extend(
                shapely.line_interpolate_point(part, np.linspace(0, part.length, n))
            )
    if not geoms:
        return
    xy = shapely.get_coordinates(geoms)
    slr_m = slr_interp(np.column_stack([xy[:, 1], xy[:, 0]]))
    near = shapely.STRtree(slr_segments.geometry.values).nearest(geoms)
    tb = bases[bases["datum_z"].notna()]
    tb_idx, dist = shapely.STRtree(tb.geometry.values).query_nearest(
        geoms, return_distance=True, all_matches=False
    )
    tb_near = tb_idx[1]
    mhhw_m = tb["datum_z"].to_numpy(float)[tb_near]
    ohw_m = mhhw_m + OHW_OFFSET_FT * FT_TO_M
    gdf = gpd.GeoDataFrame(
        {
            "slr_ft": slr_m / FT_TO_M,
            "slr_m": slr_m,
            "segment_id": slr_segments["Id"].to_numpy()[near],
            "slr_scenario": SLR_SCENARIO,
            "slr_year": SLR_YEAR,
            "mhhw_navd88_m": mhhw_m,
            "mhhw_navd88_ft": mhhw_m / FT_TO_M,
            "ohw_navd88_m": ohw_m,
            "ohw_navd88_ft": ohw_m / FT_TO_M,
            "path_id": tb["path_id"].to_numpy()[tb_near],
            "sample_id": tb["sample_id"].to_numpy()[tb_near],
            "transect_dist_m": dist,
        },
        geometry=geoms,
        crs=OUTPUT_CRS,
    )
    pyogrio.write_dataframe(
        gdf, out_path, layer="slr_used", driver="GPKG", append=out_path.exists()
    )
    print(f"  slr_used: {len(gdf)} points ({gdf['slr_ft'].min():.2f}-{gdf['slr_ft'].max():.2f} ft)")


if __name__ == "__main__":
    slr_segments = load_slr_segments(SLR_SCENARIO, SLR_YEAR, crs=OUTPUT_CRS)
    print(f"SLR {SLR_SCENARIO} {SLR_YEAR}: {len(slr_segments)} segments, "
          f"{slr_segments['slr_ft'].min():.2f}-{slr_segments['slr_ft'].max():.2f} ft")
    for region in REGIONS:
        try:
            process_region(region, slr_segments)
        except Exception as exc:
            print(f"=== {region} FAILED: {exc!r}")

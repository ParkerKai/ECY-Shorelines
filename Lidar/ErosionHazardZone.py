"""Erosion hazard zone: projected MHHW shorelines 30 and 70 years out, per county.

Uses the outputs of TransectShorelineChangeContour.py:
  OUT_ROOT / <region> / shoreline_change.gpkg                fitted rate per transect
  OUT_ROOT / <region> / shoreline / crossings_MHHW.parquet   MHHW crossing per scan
  OUT_ROOT / <region> / shoreline / shoreline_positions_polylines_MHHW.gpkg  MHHW contours

  1. Rates are cleaned and smoothed alongshore, within each path_id by measure_m:
     a Hampel filter replaces rates more than HAMPEL_K scaled MADs from the
     running median (+/- HAMPEL_HALF_M) with that median, then a Gaussian
     (SMOOTH_SIGMA_M, truncated at SMOOTH_TRUNCATE sigma) weighted by 1/ci95^2
     gives rate_smooth_m_yr.
  2. The current shoreline at each transect is the MHHW crossing from the most
     recent scan used in the fit. The MHHW contour pieces those crossings lie on
     (kept within PIECE_CLIP_M of them) form the current shoreline line.
  3. Retreat at each transect is -rate * horizon (raw or smoothed rate), signed:
     positive is landward (erosion), negative is seaward (accretion). It is capped
     at the length of the transect beyond the crossing on that side.
  4. As with the MHHW datum surface, the projected shoreline is a contour: on a
     RES_M grid (in TILE_M tiles), the signed distance to the current shoreline
     minus the IDW-interpolated retreat is contoured at 0. Where retreat is 0 this
     is the current shoreline. Each shoreline piece is first oriented so land is on
     its left (majority vote of its transects' landward directions); the sign of a
     pixel then comes from its nearest segment. Pixels past the open ends of a
     piece are left out, so the contour stops at gaps in the shoreline.
  5. The hazard zone polygon is the landward area between the current shoreline
     and the projected shoreline (eroding stretches only; accretion adds no zone).

Output, in OUT_ROOT / <region> / OUT_NAME:
  shoreline_current   current MHHW shoreline pieces
  qa_points           per transect, at its current shoreline crossing: raw rate
                      (rate_m_yr), Hampel flag and cleaned rate, smoothed rate,
                      smooth_minus_raw_m_yr, sign_flip (smoothing changed the
                      sign), and the signed retreat used for each horizon
                      (negative = seaward advance)
  shoreline_<N>yr     projected shoreline for each horizon, from the raw (unsmoothed) rate
  zone_<N>yr          erosion hazard zone polygons for each horizon, from the raw rate
  shoreline_<N>yr_sm, zone_<N>yr_sm   the same from the smoothed rate
  (qa_points eroding/retreat_/clipped_ columns carry the same "" / "_sm" suffix)
"""

import time

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio.features
import shapely
from affine import Affine
from osgeo import gdal, ogr
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from TransectShorelineChange import CROSSING_DATUM, KEYS, REGIONS
from TransectShorelineChangeContour import (
    IDW_NEIGHBOURS,
    IDW_POWER,
    NODATA,
    OUT_NAME as CHANGE_NAME,
    OUT_ROOT,
    OUTPUT_CRS,
    load_transects,
    remove_gpkg,
    shoreline_paths,
)

gdal.UseExceptions()

OUT_NAME = "erosion_hazard_zone.gpkg"
HORIZONS_YR = [30, 70]
# Layer/column suffix: "" for projections from the raw rate, "_sm" for the smoothed rate.
VARIANTS = {"": "rate_m_yr", "_sm": "rate_smooth_m_yr"}

# Alongshore smoothing of the rates (by measure_m within a path_id).
SMOOTH_SIGMA_M = 8.0
SMOOTH_TRUNCATE = 3.0

# Floor on ci95 for the 1/ci95^2 weights, so near-zero intervals do not dominate.
CI_FLOOR_M_YR = 0.025
HAMPEL_HALF_M = 3 * SMOOTH_SIGMA_M
HAMPEL_K = 3.0
MAD_FLOOR_M_YR = 0.01

# Projection surface.
RES_M = 1.0
TILE_M = 1000.0
# Extra distance beyond the largest retreat or advance over which the surface is built (m).
PAD_M = 20.0
# Current-shoreline contour pieces are kept within this distance of their crossings (m).
PIECE_CLIP_M = 10.0
MIN_LINE_LEN_M = 10.0
MIN_ZONE_AREA_M2 = 5.0
# The side of a pixel is taken against the shoreline tangent averaged over
# +/- this distance along the piece, so DEM-scale zigzags do not flip it (m).
TANGENT_HALF_M = 5.0
# Pixels whose nearest shoreline point is within this distance of an open piece end
# and that lie past that end are left out (m).
END_ZONE_M = 10.0
# Neighbouring pixels whose signed distance differs by more than this (pixels) are
# on a land-side flip between pieces and are left out of the contour.
JUMP_PX = 2.5


#################### Rates ######################


def load_rates(region):
    rates = pyogrio.read_dataframe(
        OUT_ROOT / region / CHANGE_NAME,
        layer=f"shoreline_change_{CROSSING_DATUM}",
        columns=KEYS + ["measure_m", "rate_m_yr", "change", "ci95_m_yr"],
        read_geometry=False,
    ).drop_duplicates(KEYS)
    rates = rates[np.isfinite(rates["rate_m_yr"]) & np.isfinite(rates["measure_m"])]
    return rates.sort_values(["path_id", "measure_m"], ignore_index=True)


def neighbours(path_id, measure, half):
    """Row indices within +/- half metres on the same path, as an (n, 2k+1) array
    and a validity mask. Rows must be sorted by path_id then measure."""
    code = pd.factorize(path_id)[0]
    key = code * (np.ptp(measure) + 2 * half + 1) + measure
    lo = np.searchsorted(key, key - half, "left")
    hi = np.searchsorted(key, key + half, "right")
    i = np.arange(key.size)
    k = int(max((i - lo).max(), (hi - 1 - i).max()))
    j = i[:, None] + np.arange(-k, k + 1)
    ok = (j >= lo[:, None]) & (j < hi[:, None])
    return np.clip(j, 0, key.size - 1), ok


def smooth_rates(rates):
    r = rates["rate_m_yr"].to_numpy(float)
    m = rates["measure_m"].to_numpy(float)
    pid = rates["path_id"].to_numpy()

    j, ok = neighbours(pid, m, HAMPEL_HALF_M)
    v = np.where(ok, r[j], np.nan)
    med = np.nanmedian(v, axis=1)
    mad = 1.4826 * np.nanmedian(np.abs(v - med[:, None]), axis=1)
    outlier = np.abs(r - med) > HAMPEL_K * np.maximum(mad, MAD_FLOOR_M_YR)
    clean = np.where(outlier, med, r)

    j, ok = neighbours(pid, m, SMOOTH_TRUNCATE * SMOOTH_SIGMA_M)
    ci = np.maximum(rates["ci95_m_yr"].to_numpy(float), CI_FLOOR_M_YR)
    w = np.exp(-0.5 * ((m[j] - m[:, None]) / SMOOTH_SIGMA_M) ** 2) / ci[j] ** 2
    w = np.where(ok & np.isfinite(w), w, 0.0)
    sw = w.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        smooth = np.where(sw > 0, (w * clean[j]).sum(axis=1) / sw, clean)
    return rates.assign(
        outlier=outlier, rate_clean_m_yr=clean, rate_smooth_m_yr=smooth
    )


#################### Transect points ######################


def latest_positions(region):
    """MHHW crossing from the most recent scan that entered the rate fit."""
    c = pd.read_parquet(
        shoreline_paths(region)["crossings"],
        columns=KEYS + ["scan", "contour_id", "year", "dist_m", "x", "y", "sigma_x_m"],
    )
    # change_rates drops crossings without sigma_x_m, so do the same here.
    c = c.dropna(subset=["sigma_x_m"])
    c = c.sort_values(KEYS + ["year"]).drop_duplicates(KEYS, keep="last")
    return c.assign(scan_year=(c["year"] - 0.5).astype(int)).drop(
        columns=["year", "sigma_x_m"]
    )


def transect_points(region, rates):
    """Current shoreline point, transect line and retreat per transect."""
    _, transects = load_transects(region)
    df = rates.merge(latest_positions(region), on=KEYS, how="inner").merge(
        pd.DataFrame(
            {
                "path_id": transects["path_id"],
                "sample_id": transects["sample_id"],
                "line": transects.geometry.values,
            }
        ),
        on=KEYS,
        how="inner",
    )
    df = df.sort_values(["path_id", "measure_m"], ignore_index=True)

    # Transects run seaward -> landward, so dist_m is the room on the seaward side.
    seaward = np.maximum(df["dist_m"].to_numpy(), 0.0)
    landward = np.maximum(shapely.length(df["line"].to_numpy()) - seaward, 0.0)
    extra = {}
    for v, col in VARIANTS.items():
        rate = df[col].to_numpy()
        extra[f"eroding{v}"] = rate < 0
        for h in HORIZONS_YR:
            retreat = -rate * h
            extra[f"clipped_{h}yr{v}"] = (retreat > landward) | (-retreat > seaward)
            extra[f"retreat_{h}yr{v}_m"] = np.clip(retreat, -seaward, landward)
    return df.assign(**extra)


def qa_points(pts):
    """Raw, cleaned and smoothed rates at each transect's current shoreline point."""
    cols = (
        KEYS
        + ["measure_m", "scan", "scan_year", "dist_m", "change", "ci95_m_yr",
           "rate_m_yr", "outlier", "rate_clean_m_yr", "rate_smooth_m_yr"]
                   + [f"eroding{v}" for v in VARIANTS]
                   + [c for h in HORIZONS_YR for v in VARIANTS
                      for c in (f"retreat_{h}yr{v}_m", f"clipped_{h}yr{v}")]
    )
    qa = pts[cols].assign(
        smooth_minus_raw_m_yr=pts["rate_smooth_m_yr"] - pts["rate_m_yr"],
        sign_flip=np.sign(pts["rate_smooth_m_yr"]) != np.sign(pts["rate_m_yr"]),
    )
    return gpd.GeoDataFrame(
        qa, geometry=gpd.points_from_xy(pts["x"], pts["y"]), crs=OUTPUT_CRS
    )


def orient_shoreline(shore, pts):
    """Reverse pieces so land (the transects' landward direction) is on their left,
    by majority vote of the crossings on each piece."""
    lines = shore.geometry.values
    p = shapely.points(pts[["x", "y"]].to_numpy())
    (pi, li), dist = shapely.STRtree(lines).query_nearest(
        p, return_distance=True, all_matches=False
    )
    keep = dist <= RES_M
    pi, li = pi[keep], li[keep]

    def direction(geoms, at):
        length = shapely.length(geoms)
        a = shapely.get_coordinates(shapely.line_interpolate_point(geoms, np.clip(at - 1, 0, length)))
        b = shapely.get_coordinates(shapely.line_interpolate_point(geoms, np.clip(at + 1, 0, length)))
        return b - a

    tangent = direction(lines[li], shapely.line_locate_point(lines[li], p[pi]))
    landward = direction(pts["line"].to_numpy()[pi], pts["dist_m"].to_numpy()[pi])
    cross = tangent[:, 0] * landward[:, 1] - tangent[:, 1] * landward[:, 0]
    vote = np.bincount(li, weights=np.sign(cross), minlength=len(lines))
    flip = vote < 0
    shore = shore.copy()
    shore.loc[flip, "geometry"] = shapely.reverse(lines[flip])
    print(f"  {int(flip.sum())} of {len(lines)} shoreline pieces reversed to put land on the left")
    return shore


def shoreline_segments(lines):
    """Straight segments of the oriented shoreline with the piece's tangent at each
    segment averaged over +/- TANGENT_HALF_M, and the open ends of each piece."""
    xy, part = shapely.get_coordinates(lines, return_index=True)
    step = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1)]
    step[np.r_[True, part[1:] != part[:-1]]] = 0.0
    groups = np.split(np.arange(len(xy)), np.flatnonzero(np.diff(part)) + 1)
    along = np.zeros(len(xy))
    tangent = np.zeros((len(xy) - 1, 2))
    for sel in groups:
        along[sel] = np.cumsum(step[sel])
    mid = (along[:-1] + along[1:]) / 2
    for sel in groups:
        if sel.size < 2:
            continue
        seg = sel[:-1]
        s, x, y = along[sel], xy[sel, 0], xy[sel, 1]
        lo, hi = mid[seg] - TANGENT_HALF_M, mid[seg] + TANGENT_HALF_M
        if lines[part[sel[0]]].is_closed:
            # Wrap around so the tangent is defined across the closing vertex.
            lo, hi = np.mod(lo, s[-1]), np.mod(hi, s[-1])
        tangent[seg, 0] = np.interp(hi, s, x) - np.interp(lo, s, x)
        tangent[seg, 1] = np.interp(hi, s, y) - np.interp(lo, s, y)

    same = part[1:] == part[:-1]
    a, b, seg_part, tangent = xy[:-1][same], xy[1:][same], part[:-1][same], tangent[same]
    seg_along = along[:-1][same]
    keep = np.any(a != b, axis=1)
    a, b, seg_part, tangent, seg_along = (
        a[keep], b[keep], seg_part[keep], tangent[keep], seg_along[keep]
    )

    # Open ends: the end point and the outward direction over END_ZONE_M.
    length = shapely.length(lines)
    open_line = ~shapely.is_closed(lines)
    ends = {}
    for name, at, near in (("start", 0.0, END_ZONE_M), ("end", length, length - END_ZONE_M)):
        tip = shapely.get_coordinates(shapely.line_interpolate_point(lines, at))
        inner = shapely.get_coordinates(
            shapely.line_interpolate_point(lines, np.clip(near, 0, length))
        )
        ends[name] = (tip, tip - inner)
    return {
        "a": a, "b": b, "tangent": tangent, "piece": seg_part, "along": seg_along,
        "length": length, "open": open_line, "ends": ends,
    }


def current_shoreline(region, pts):
    """MHHW contour pieces holding the latest crossings, kept near those crossings."""
    path = shoreline_paths(region)["positions_polylines"]
    rows = []
    for scan, g in pts.groupby("scan"):
        c = pyogrio.read_dataframe(path, layer=scan, columns=["contour_id"])
        geoms = dict(zip(c["contour_id"], c.geometry.values))
        for cid, gg in g.groupby("contour_id"):
            if cid not in geoms:
                continue
            near = shapely.buffer(
                shapely.multipoints(gg[["x", "y"]].to_numpy()), PIECE_CLIP_M
            )
            for part in shapely.get_parts(shapely.intersection(geoms[cid], near)):
                if part.geom_type == "LineString" and not part.is_empty:
                    rows.append(
                        {"scan": scan, "contour_id": cid,
                         "year": int(gg["scan_year"].iloc[0]), "geometry": part}
                    )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=OUTPUT_CRS)


#################### Projection surface ######################


def contour_zero(f, transform):
    h, w = f.shape
    ds = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Float32)
    ds.SetGeoTransform(transform.to_gdal())
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(NODATA)
    band.WriteArray(f)
    ods = ogr.GetDriverByName("MEM").CreateDataSource("")
    layer = ods.CreateLayer("contour", None, ogr.wkbLineString)
    layer.CreateField(ogr.FieldDefn("contour_id", ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn("level", ogr.OFTReal))
    gdal.ContourGenerateEx(
        band, layer,
        options=["FIXED_LEVELS=0", f"NODATA={NODATA}", "ID_FIELD=0", "ELEV_FIELD=1"],
    )
    return [shapely.from_wkb(bytes(ft.GetGeometryRef().ExportToWkb())) for ft in layer]


def project(pts, shore):
    """Projected shoreline lines and hazard zone polygons per horizon."""
    seg = shoreline_segments(shore.geometry.values)
    a, tangent, piece = seg["a"], seg["tangent"], seg["piece"]
    ab = seg["b"] - a
    ab2 = (ab ** 2).sum(axis=1)
    seg_geoms = shapely.linestrings(np.stack([a, seg["b"]], axis=1))
    tree = shapely.STRtree(seg_geoms)
    kd = cKDTree(pts[["x", "y"]].to_numpy())
    retreat = {
        (h, v): pts[f"retreat_{h}yr{v}_m"].to_numpy()
        for h in HORIZONS_YR for v in VARIANTS
    }
    halo = max(np.abs(r).max() for r in retreat.values()) + PAD_M
    n = int(round((TILE_M + 2 * halo) / RES_M))
    k = min(IDW_NEIGHBOURS, len(pts))

    x0, y0, x1, y1 = shapely.total_bounds(seg_geoms)
    x0, y0 = np.floor(x0 / TILE_M) * TILE_M, np.floor(y0 / TILE_M) * TILE_M
    parts = {k: {"lines": [], "zones": []} for k in retreat}
    for tx in np.arange(x0, x1, TILE_M):
        for ty in np.arange(y0, y1, TILE_M):
            core = shapely.box(tx, ty, tx + TILE_M, ty + TILE_M)
            if not tree.query(core, predicate="dwithin", distance=halo).size:
                continue
            left, top = tx - halo, ty + TILE_M + halo
            hit = tree.query(shapely.box(left, top - n * RES_M, left + n * RES_M, top))
            transform = Affine(RES_M, 0, left, 0, -RES_M, top)
            seg_id = rasterio.features.rasterize(
                zip(seg_geoms[hit], hit + 1), out_shape=(n, n), transform=transform,
                all_touched=True, fill=0, dtype="int32",
            )
            dist_px, (ir, ic) = distance_transform_edt(seg_id == 0, return_indices=True)

            r, c = np.nonzero(dist_px * RES_M <= halo)
            p = np.column_stack([left + (c + 0.5) * RES_M, top - (r + 0.5) * RES_M])
            # Nearest segment (via the nearest line pixel): exact distance, side
            # from the smoothed tangent (land is on the left), and pixels past the
            # open ends of a piece left out.
            s = seg_id[ir[r, c], ic[r, c]] - 1
            ap = p - a[s]
            t = np.clip((ap * ab[s]).sum(axis=1) / ab2[s], 0, 1)
            fp = p - (a[s] + t[:, None] * ab[s])
            d = np.linalg.norm(fp, axis=1)
            landward = (tangent[s, 0] * fp[:, 1] - tangent[s, 1] * fp[:, 0]) > 0
            pc = piece[s]
            at = seg["along"][s] + t * np.sqrt(ab2[s])
            ok = np.ones(len(s), dtype=bool)
            for name, near_end in (
                ("start", at <= END_ZONE_M),
                ("end", at >= seg["length"][pc] - END_ZONE_M),
            ):
                tip, out = seg["ends"][name]
                past = ((p - tip[pc]) * out[pc]).sum(axis=1) > 0
                ok &= ~(seg["open"][pc] & near_end & past)
            r, c, p, d, landward = r[ok], c[ok], p[ok], d[ok], landward[ok]
            dist, idx = kd.query(p, k=k)
            if k == 1:
                dist, idx = dist[:, None], idx[:, None]
            signed = np.where(landward, d, -d)
            # A true signed distance changes by at most ~1 pixel between
            # neighbours; larger jumps are where neighbouring pieces disagree on
            # the land side, and are left out so no contour traces them.
            grid = np.full((n, n), np.nan)
            grid[r, c] = signed
            flip = np.zeros((n, n), dtype=bool)
            for axis in (0, 1):
                jump = np.abs(np.diff(grid, axis=axis)) > JUMP_PX * RES_M
                lo = [slice(None)] * 2
                hi = [slice(None)] * 2
                lo[axis], hi[axis] = slice(None, -1), slice(1, None)
                flip[tuple(lo)] |= jump
                flip[tuple(hi)] |= jump
            smooth = ~flip[r, c]
            w = 1.0 / np.maximum(dist, RES_M) ** IDW_POWER
            for key in retreat:
                rp = (w * retreat[key][idx]).sum(axis=1) / w.sum(axis=1)
                f = np.full((n, n), NODATA, dtype="float32")
                f[r[smooth], c[smooth]] = (signed - rp)[smooth]
                for g in contour_zero(f, transform):
                    g = shapely.intersection(g, core)
                    if not g.is_empty:
                        parts[key]["lines"].append(g)
                # The zone includes the shoreline pixels so it is not split from them.
                zone = np.zeros((n, n), dtype="uint8")
                zone[r, c] = (rp > 0) & (signed < rp) & (signed > -RES_M)
                if zone.any():
                    polys = [
                        shapely.geometry.shape(s)
                        for s, _ in rasterio.features.shapes(
                            zone, mask=zone.astype(bool), transform=transform
                        )
                    ]
                    g = shapely.intersection(shapely.union_all(polys), core)
                    if not g.is_empty:
                        parts[key]["zones"].append(g)

    out = {}
    for key in retreat:
        h = key[0]
        merged = shapely.line_merge(shapely.union_all(parts[key]["lines"]))
        merged = [
            g for g in shapely.get_parts(merged)
            if g.geom_type == "LineString" and g.length >= MIN_LINE_LEN_M
        ]
        zone = shapely.make_valid(
            shapely.union_all(parts[key]["zones"]).simplify(RES_M / 2)
        )
        zone = [
            g for g in shapely.get_parts(zone)
            if g.geom_type == "Polygon" and g.area >= MIN_ZONE_AREA_M2
        ]
        out[key] = (
            gpd.GeoDataFrame(
                {"horizon_yr": h, "length_m": shapely.length(merged)},
                geometry=merged, crs=OUTPUT_CRS,
            ),
            gpd.GeoDataFrame(
                {"horizon_yr": h, "area_m2": shapely.area(zone)},
                geometry=zone, crs=OUTPUT_CRS,
            ),
        )
    return out


#################### Per-region driver ######################


def process_region(region):
    print(f"\n=== {region} ===")
    started = time.time()
    rates = smooth_rates(load_rates(region))
    print(
        f"  {len(rates)} rates, {int(rates['outlier'].sum())} outliers replaced; "
        f"{int((rates['rate_m_yr'] < 0).sum())} negative raw, "
        f"{int((rates['rate_smooth_m_yr'] < 0).sum())} negative smoothed"
    )
    pts = transect_points(region, rates)
    shore = orient_shoreline(current_shoreline(region, pts), pts)
    print(f"  {len(pts)} transects on {len(shore)} current shoreline pieces")
    for h in HORIZONS_YR:
        for v in VARIANTS:
            r = pts[f"retreat_{h}yr{v}_m"]
            print(
                f"  {h} yr{v}: max retreat {r.max():.1f} m, max advance {-r.min():.1f} m, "
                f"{int(pts[f'clipped_{h}yr{v}'].sum())} capped at the transect end"
            )

    projected = project(pts, shore)

    out_path = OUT_ROOT / region / OUT_NAME
    remove_gpkg(out_path)
    pyogrio.write_dataframe(shore, out_path, layer="shoreline_current", driver="GPKG")
    pyogrio.write_dataframe(
        qa_points(pts), out_path, layer="qa_points", driver="GPKG", append=True
    )
    for (h, v), (lines, zones) in projected.items():
        for layer, gdf in ((f"shoreline_{h}yr{v}", lines), (f"zone_{h}yr{v}", zones)):
            if len(gdf):
                pyogrio.write_dataframe(
                    gdf, out_path, layer=layer, driver="GPKG", append=True
                )
        print(
            f"  {h} yr{v}: {len(lines)} lines ({lines['length_m'].sum() / 1e3:.1f} km), "
            f"{len(zones)} zone polygons ({zones['area_m2'].sum() / 1e4:.1f} ha)"
        )
    print(f"Wrote {out_path} ({time.time() - started:.0f} s)")


#################### Main ######################


if __name__ == "__main__":
    for region in REGIONS:
        if not (OUT_ROOT / region / CHANGE_NAME).exists():
            print(f"=== {region}: no {CHANGE_NAME}, skipped")
            continue
        try:
            process_region(region)
        except Exception as exc:
            print(f"=== {region} FAILED: {exc!r}")

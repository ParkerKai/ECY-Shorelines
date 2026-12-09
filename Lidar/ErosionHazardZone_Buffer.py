"""Erosion hazard zone using point-based spatially variable distance buffers.

Workflow:
  1. Load shoreline change rates from transect intersections
  2. Segment the current MHHW shoreline into 1-meter segments
  3. Interpolate shoreline change rates to all segments
  4. Apply rate cleaning (Hampel filter) and smoothing
  5. Calculate retreat for each time horizon
  6. Project shorelines using point-based buffers with smooth interpolation
  7. Create erosion hazard zone polygons between current and projected shorelines

Output in OUT_ROOT / <region> / OUT_NAME:
  shoreline_current   current MHHW shoreline pieces
  shoreline_segments  1m MHHW shoreline segments with interpolated rates
  qa_points           transect intersections with rate and retreat values
  shoreline_<N>yr     projected shoreline for each horizon from raw rate
  zone_<N>yr          erosion hazard zone polygons from raw rate
  shoreline_<N>yr_sm  projected shoreline from smoothed rate
  zone_<N>yr_sm       erosion hazard zone polygons from smoothed rate
"""

import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import LineString, Point, Polygon

from TransectShorelineChange import CROSSING_DATUM, KEYS, REGIONS
from TransectShorelineChangeContour import (
    IDW_NEIGHBOURS,
    IDW_POWER,
    OUT_NAME as CHANGE_NAME,
    OUT_ROOT,
    OUTPUT_CRS,
    load_transects,
    remove_gpkg,
    shoreline_paths,
)

from point_buffer import project_shorelines_point_buffer

# ============================================================================
# CONFIGURATION
# ============================================================================

OUT_NAME = "erosion_hazard_zone.gpkg"

# Processing horizons and variants
HORIZONS_YR = [30, 70]
VARIANTS = {"": "rate_m_yr", "_sm": "rate_smooth_m_yr"}

# Segmentation
SEGMENT_LENGTH_M = 1.0

# Rate smoothing (alongshore)
SMOOTH_SIGMA_M = 8.0
SMOOTH_TRUNCATE = 3.0

# Hampel filter (outlier detection)
CI_FLOOR_M_YR = 0.025
HAMPEL_HALF_M = 3 * SMOOTH_SIGMA_M
HAMPEL_K = 3.0
MAD_FLOOR_M_YR = 0.01

# Output filtering
MIN_LINE_LEN_M = 10.0
MIN_ZONE_AREA_M2 = 5.0

# Shoreline piece clipping distance
PIECE_CLIP_M = 10.0

# Point buffer smoothing method: "spline" or "savitzky_golay"
POINT_BUFFER_METHOD = "savitzky_golay"

# Regions to process (use REGIONS from TransectShorelineChange for all)
REGIONS_TO_PROCESS = REGIONS


# ============================================================================
# GEOPACKAGE OPTIMIZATION
# ============================================================================


def optimize_gpkg(out_path):
    """Optimize GeoPackage database for compatibility with ArcGIS and other tools.
    
    Runs ANALYZE, VACUUM, and PRAGMA optimize to compact the SQLite database
    and improve spatial index performance.
    """
    import sqlite3
    
    try:
        conn = sqlite3.connect(str(out_path))
        cursor = conn.cursor()
        
        cursor.execute("ANALYZE")
        cursor.execute("VACUUM")
        cursor.execute("PRAGMA optimize")
        
        conn.commit()
        conn.close()
        print("    GeoPackage optimized")
    except Exception as e:
        print(f"    Warning: Could not optimize GeoPackage: {e}")


# ============================================================================
# RATE LOADING AND TRANSECT INTERSECTIONS
# ============================================================================


def load_rates(region):
    """Load shoreline change rates from shoreline_change.gpkg."""
    rates = pyogrio.read_dataframe(
        OUT_ROOT / region / CHANGE_NAME,
        layer=f"shoreline_change_{CROSSING_DATUM}",
        columns=KEYS + ["measure_m", "rate_m_yr", "change", "ci95_m_yr"],
        read_geometry=False,
    ).drop_duplicates(KEYS)
    rates = rates[np.isfinite(rates["rate_m_yr"]) & np.isfinite(rates["measure_m"])]
    return rates.sort_values(["path_id", "measure_m"], ignore_index=True)


def latest_positions(region):
    """MHHW crossing from the most recent scan that entered the rate fit."""
    c = pd.read_parquet(
        shoreline_paths(region)["crossings"],
        columns=KEYS + ["scan", "contour_id", "year", "dist_m", "x", "y", "sigma_x_m"],
    )
    c = c.dropna(subset=["sigma_x_m"])
    c = c.sort_values(KEYS + ["year"]).drop_duplicates(KEYS, keep="last")
    return c.assign(scan_year=(c["year"] - 0.5).astype(int)).drop(
        columns=["year", "sigma_x_m"]
    )


def transect_intersections(region, rates):
    """Get transect endpoints and intersection info for rate transfer."""
    _, transects = load_transects(region)
    
    # Merge transects with their rates and latest positions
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
    
    # Transects run seaward -> landward, so dist_m is room on seaward side
    seaward = np.maximum(df["dist_m"].to_numpy(), 0.0)
    landward = np.maximum(shapely.length(df["line"].to_numpy()) - seaward, 0.0)
    
    extra = {}
    rate = df["rate_m_yr"].to_numpy()
    extra["eroding"] = rate < 0
    for h in HORIZONS_YR:
        retreat = -rate * h
        # Track clipping for QA but don't apply it
        extra[f"clipped_{h}yr"] = (retreat > landward) | (-retreat > seaward)
        extra[f"retreat_{h}yr_m"] = retreat
    
    return df.assign(**extra)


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


# ============================================================================
# SHORELINE SEGMENTATION AND PERPENDICULAR COMPUTATION
# ============================================================================


def compute_line_perpendiculars(coords):
    """Compute normalized perpendiculars for all points on a line.
    
    Uses central differences for interior points, forward/backward at ends.
    Returns perpendicular unit vectors (tangent rotated 90° counter-clockwise).
    """
    n = len(coords)
    tangents = np.zeros((n, 2))
    
    # Central differences for interior points
    for i in range(1, n - 1):
        tangents[i] = coords[i + 1] - coords[i - 1]
    
    # Forward and backward differences at ends
    tangents[0] = coords[1] - coords[0]
    tangents[-1] = coords[-1] - coords[-2]
    
    # Rotate 90° counter-clockwise and normalize
    # Perpendicular to (tx, ty) is (-ty, tx)
    perps = np.zeros_like(tangents)
    for i in range(n):
        tx, ty = tangents[i]
        norm = np.sqrt(tx**2 + ty**2)
        if norm > 1e-6:
            perps[i] = np.array([-ty / norm, tx / norm])
        else:
            perps[i] = np.array([0, 0])
    
    return perps


def sample_perpendiculars_for_segments(piece_segments, full_line_coords):
    """Sample perpendiculars for each segment from pre-computed full-line perpendiculars.
    
    Finds the nearest point on the full line for each segment's midpoint and uses
    the perpendicular at that point. This ensures perpendiculars are consistent
    across adjacent segments.
    
    Args:
        piece_segments: GeoDataFrame of segments for one shoreline piece
        full_line_coords: (N, 2) array of full line coordinates
    
    Returns:
        Updated piece_segments with consistent perp_x, perp_y from full line
    """
    # Compute perpendiculars once for entire line
    perps_full = compute_line_perpendiculars(full_line_coords)
    
    # For each segment, find the nearest point on full line and sample perpendicular
    updated_segments = piece_segments.copy()
    
    for idx, row in updated_segments.iterrows():
        # Get segment's midpoint
        seg_mid = np.array([row['mid_x'], row['mid_y']])
        
        # Find nearest point in full line
        dists = np.linalg.norm(full_line_coords - seg_mid, axis=1)
        nearest_idx = np.argmin(dists)
        
        # Use perpendicular at that point
        perp = perps_full[nearest_idx]
        updated_segments.at[idx, 'tangent_x'] = perp[0]
        updated_segments.at[idx, 'tangent_y'] = perp[1]
    
    return updated_segments


def segment_shoreline(shoreline_gdf):
    """Break MHHW shoreline into equal 1-meter segments with midpoint coordinates."""
    rows = []
    
    for idx, row in shoreline_gdf.iterrows():
        geom = row.geometry
        if geom.geom_type != "LineString" or geom.is_empty:
            continue
        
        total_length = geom.length
        num_segments = max(1, int(np.round(total_length / SEGMENT_LENGTH_M)))
        actual_segment_length = total_length / num_segments
        
        segment_starts = np.arange(num_segments) * actual_segment_length
        segment_ends = (np.arange(num_segments) + 1) * actual_segment_length
        segment_mids = (segment_starts + segment_ends) / 2
        
        start_pts = np.array([geom.interpolate(d).coords[0] for d in segment_starts])
        end_pts = np.array([geom.interpolate(d).coords[0] for d in segment_ends])
        mid_pts = np.array([geom.interpolate(d).coords[0] for d in segment_mids])
        
        for i in range(num_segments):
            segment_line = LineString([start_pts[i], end_pts[i]])
            
            rows.append(
                {
                    "piece_id": idx,
                    "segment_id": i,
                    "start_dist_m": segment_starts[i],
                    "end_dist_m": segment_ends[i],
                    "segment_length_m": actual_segment_length,
                    "mid_x": mid_pts[i, 0],
                    "mid_y": mid_pts[i, 1],
                    "tangent_x": np.nan,
                    "tangent_y": np.nan,
                    "scan": row.get("scan"),
                    "contour_id": row.get("contour_id"),
                    "year": row.get("year"),
                    "geometry": segment_line,
                }
            )
    
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=OUTPUT_CRS)


def compute_consistent_perpendiculars(segments):
    """Recompute perpendiculars for all segments using full-line approach.
    
    Groups segments by piece, reconstructs the full line, computes perpendiculars
    for the entire line, then samples perpendiculars for each segment.
    This ensures adjacent segments have nearly identical perpendiculars.
    """
    segments_with_perps = []
    
    for piece_id in segments["piece_id"].unique():
        piece_segs = segments[segments["piece_id"] == piece_id].copy().sort_values("segment_id")
        
        # Reconstruct full line coordinates from segments
        all_coords = []
        for _, seg in piece_segs.iterrows():
            coords_seg = list(seg.geometry.coords)
            # Add all but last coordinate to avoid duplication
            all_coords.extend(coords_seg[:-1])
        # Add the last coordinate from the last segment
        if len(piece_segs) > 0:
            all_coords.append(list(piece_segs.iloc[-1].geometry.coords)[-1])
        
        full_line_coords = np.array(all_coords)
        
        # Sample perpendiculars from full line for each segment
        piece_segs_updated = sample_perpendiculars_for_segments(piece_segs, full_line_coords)
        segments_with_perps.append(piece_segs_updated)
    
    return pd.concat(segments_with_perps, ignore_index=True) if segments_with_perps else segments


# ============================================================================
# RATE INTERPOLATION AND CLEANING
# ============================================================================


def neighbours(path_id, measure, half):
    """Row indices within +/- half metres on the same path."""
    code = pd.factorize(path_id)[0]
    key = code * (np.ptp(measure) + 2 * half + 1) + measure
    order = np.argsort(key, kind="stable")
    skey = key[order]
    lo = np.searchsorted(skey, skey - half, "left")
    hi = np.searchsorted(skey, skey + half, "right")
    return order, lo, hi


def window_chunks(lo, hi, chunk=2000):
    """Yield (rows, j, ok) windows in sorted space, chunked to bound memory."""
    n = lo.size
    for s in range(0, n, chunk):
        i = np.arange(s, min(s + chunk, n))
        k = int(max((i - lo[i]).max(), (hi[i] - 1 - i).max()))
        j = i[:, None] + np.arange(-k, k + 1)
        ok = (j >= lo[i, None]) & (j < hi[i, None])
        yield i, np.clip(j, 0, n - 1), ok


def interpolate_rates_to_segments(segments, intersections):
    """Interpolate rates from transect intersections to shoreline segments using KDTree."""
    if len(intersections) == 0 or len(segments) == 0:
        return segments.assign(
            rate_m_yr=np.nan,
            ci95_m_yr=np.nan,
            change=np.nan,
            measure_m=np.nan,
        )
    
    from scipy.spatial import cKDTree
    
    # Build spatial index of segment midpoints
    seg_points = np.column_stack([segments["mid_x"], segments["mid_y"]])
    transect_points = intersections[["x", "y"]].values
    
    # Build KDTree for transects
    tree = cKDTree(transect_points)
    
    # Find k nearest neighbors for each segment
    k = min(IDW_NEIGHBOURS, len(intersections))
    dists, indices = tree.query(seg_points, k=k)
    
    # Handle case where k=1 returns 1D arrays
    if k == 1:
        dists = dists[:, None]
        indices = indices[:, None]
    
    # Vectorized IDW interpolation
    weights = 1.0 / np.maximum(dists, 0.1) ** IDW_POWER
    weight_sums = weights.sum(axis=1, keepdims=True)
    
    def idw(col):
        vals = intersections[col].to_numpy(dtype="float64", na_value=np.nan)
        return (vals[indices] * weights).sum(axis=1) / weight_sums.ravel()

    rates_arr = idw("rate_m_yr")
    ci95_arr = idw("ci95_m_yr")
    measure_arr = idw("measure_m")
    change_arr = intersections["change"].iloc[indices[:, 0]].values
    
    return segments.assign(
        rate_m_yr=rates_arr,
        ci95_m_yr=ci95_arr,
        change=change_arr,
        measure_m=measure_arr,
    )


def smooth_segment_rates(segments):
    """Apply Hampel filter and Gaussian smoothing to segment rates."""
    if len(segments) == 0 or segments["rate_m_yr"].isna().all():
        return segments.assign(
            outlier=False,
            rate_clean_m_yr=np.nan,
            rate_smooth_m_yr=np.nan,
        )
    
    r = segments["rate_m_yr"].to_numpy(float)
    m = segments["measure_m"].to_numpy(float)
    pid = segments["path_id"].to_numpy() if "path_id" in segments.columns else np.zeros(len(r), dtype=int)
    
    # Hampel filter
    # All work is done in (path, measure)-sorted space, then mapped back
    order, lo, hi = neighbours(pid, m, HAMPEL_HALF_M)
    rs, ms = r[order], m[order]
    ci = np.maximum(segments["ci95_m_yr"].to_numpy(float), CI_FLOOR_M_YR)[order]
    n = len(rs)
    
    med = np.empty(n)
    mad = np.empty(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, j, ok in window_chunks(lo, hi):
            v = np.where(ok, rs[j], np.nan)
            med[i] = np.nanmedian(v, axis=1)
            mad[i] = 1.4826 * np.nanmedian(np.abs(v - med[i, None]), axis=1)
    outlier_s = np.abs(rs - med) > HAMPEL_K * np.maximum(mad, MAD_FLOOR_M_YR)
    clean_s = np.where(outlier_s, med, rs)
    
    # Gaussian smoothing
    _, lo, hi = neighbours(pid, m, SMOOTH_TRUNCATE * SMOOTH_SIGMA_M)
    smooth_s = np.empty(n)
    for i, j, ok in window_chunks(lo, hi):
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.exp(-0.5 * ((ms[j] - ms[i, None]) / SMOOTH_SIGMA_M) ** 2) / ci[j] ** 2
            w = np.where(ok & np.isfinite(w), w, 0.0)
            sw = w.sum(axis=1)
            smooth_s[i] = np.where(sw > 0, (w * clean_s[j]).sum(axis=1) / sw, clean_s[i])
    
    outlier = np.empty(n, dtype=bool)
    clean = np.empty(n)
    smooth = np.empty(n)
    outlier[order], clean[order], smooth[order] = outlier_s, clean_s, smooth_s
    
    return segments.assign(
        outlier=outlier,
        rate_clean_m_yr=clean,
        rate_smooth_m_yr=smooth,
    )


# ============================================================================
# RETREAT CALCULATION
# ============================================================================


def calculate_retreat(segments):
    """Calculate retreat for each horizon and variant."""
    seaward = np.zeros(len(segments))
    landward = np.zeros(len(segments))
    
    geoms = segments.geometry.values
    for i, geom in enumerate(geoms):
        if geom.geom_type == "LineString":
            coords = np.array(geom.coords)
            if len(coords) >= 2:
                landward[i] = np.linalg.norm(coords[-1] - coords[0])
    
    extra = {}
    for v, col in VARIANTS.items():
        if col not in segments.columns:
            continue
        rate = segments[col].to_numpy()
        extra[f"eroding{v}"] = rate < 0
        for h in HORIZONS_YR:
            retreat = -rate * h
            extra[f"clipped_{h}yr{v}"] = (retreat > landward) | (-retreat > seaward)
            extra[f"retreat_{h}yr{v}_m"] = retreat
    
    return segments.assign(**extra)


# ============================================================================
# QA OUTPUT
# ============================================================================


def qa_points_output(intersections):
    """Create QA points at transect-shoreline intersections."""
    cols = (
        KEYS
        + [
            "measure_m",
            "scan",
            "scan_year",
            "dist_m",
            "change",
            "ci95_m_yr",
            "rate_m_yr",
            "rate_clean_m_yr",
            "rate_smooth_m_yr",
        ]
        + [f"eroding{v}" for v in VARIANTS]
        + [
            c
            for h in HORIZONS_YR
            for v in VARIANTS
            for c in (f"retreat_{h}yr{v}_m", f"clipped_{h}yr{v}")
        ]
    )
    
    # Keep only available columns
    available_cols = [c for c in cols if c in intersections.columns]
    qa = intersections[available_cols].copy()
    
    if "rate_smooth_m_yr" in qa.columns and "rate_m_yr" in qa.columns:
        qa["smooth_minus_raw_m_yr"] = qa["rate_smooth_m_yr"] - qa["rate_m_yr"]
        qa["sign_flip"] = np.sign(qa["rate_smooth_m_yr"]) != np.sign(qa["rate_m_yr"])
    
    return gpd.GeoDataFrame(
        qa,
        geometry=gpd.points_from_xy(intersections["x"], intersections["y"]),
        crs=OUTPUT_CRS,
    )


# ============================================================================
# REGION PROCESSING
# ============================================================================


def process_region(region):
    """Process a region for erosion hazard zones using point-based buffer method."""
    print(f"\n=== {region} ===")
    started = time.time()
    
    # Step 1: Load rates
    print("  Loading rates...")
    rates = load_rates(region)
    print(f"  {len(rates)} raw rates loaded ({time.time() - started:.1f}s)")
    
    # Step 1b: Get current shoreline and segment it
    print("  Loading latest positions...")
    latest_pos = latest_positions(region)
    print(f"  {len(latest_pos)} latest positions loaded ({time.time() - started:.1f}s)")
    
    print("  Loading current shoreline...")
    shore = current_shoreline(
        region,
        pd.DataFrame(
            {
                "x": latest_pos["x"],
                "y": latest_pos["y"],
                "scan": latest_pos["scan"],
                "contour_id": latest_pos["contour_id"],
                "scan_year": latest_pos["scan_year"],
            }
        ),
    )
    print(f"  {len(shore)} current MHHW shoreline pieces loaded ({time.time() - started:.1f}s)")
    
    print("  Segmenting shoreline...")
    segments = segment_shoreline(shore)
    print(f"  {len(segments)} shoreline segments created ({time.time() - started:.1f}s)")
    
    # Compute consistent perpendiculars from full lines
    print("  Computing consistent perpendiculars...")
    segments = compute_consistent_perpendiculars(segments)
    print(f"  Perpendiculars computed ({time.time() - started:.1f}s)")
    
    # Step 2: Get transect intersections
    print("  Getting transect intersections...")
    intersections = transect_intersections(region, rates)
    print(f"  {len(intersections)} transect-shoreline intersections loaded ({time.time() - started:.1f}s)")
    
    # Step 3: Interpolate rates to segments
    print("  Interpolating rates to segments...")
    segments = interpolate_rates_to_segments(segments, intersections)
    segments_valid = segments[segments["rate_m_yr"].notna()].copy()
    print(f"  {len(segments_valid)} segments have interpolated rates ({time.time() - started:.1f}s)")
    
    # Step 4: Clean and smooth rates on segments
    print("  Cleaning and smoothing rates...")
    segments_cleaned = smooth_segment_rates(segments_valid)
    print(
        f"  {int(segments_cleaned['outlier'].sum())} outliers replaced; "
        f"{int((segments_cleaned['rate_m_yr'] < 0).sum())} negative raw, "
        f"{int((segments_cleaned['rate_smooth_m_yr'] < 0).sum())} negative smoothed ({time.time() - started:.1f}s)"
    )
    
    # Step 5: Calculate retreat for both raw and smoothed rates
    print("  Calculating retreat...")
    segments_retreat = calculate_retreat(segments_cleaned)
    
    # Step 6: Project shorelines using point-based buffers
    for h in HORIZONS_YR:
        for v in VARIANTS:
            r = segments_retreat[f"retreat_{h}yr{v}_m"]
            print(
                f"  {h} yr{v}: max retreat {r.max():.1f} m, max advance {-r.min():.1f} m, "
                f"{int(segments_retreat[f'clipped_{h}yr{v}'].sum())} capped"
            )
    
    print("  Projecting shorelines with point-based buffers...")
    start_project = time.time()
    
    projected = project_shorelines_point_buffer(
        segments_retreat, intersections, method=POINT_BUFFER_METHOD
    )
    
    print(f"  Projection complete ({time.time() - start_project:.1f}s)")
    
    # Step 7: Output results
    print("  Writing output...")
    out_path = OUT_ROOT / region / OUT_NAME
    remove_gpkg(out_path)
    
    pyogrio.write_dataframe(shore, out_path, layer="shoreline_current", driver="GPKG")
    pyogrio.write_dataframe(
        segments_retreat, out_path, layer="shoreline_segments", driver="GPKG", append=True
    )
    pyogrio.write_dataframe(
        qa_points_output(intersections), out_path, layer="qa_points", driver="GPKG", append=True
    )
    
    for (h, v), (lines, zones) in projected.items():
        for layer, gdf in ((f"shoreline_{h}yr{v}", lines), (f"zone_{h}yr{v}", zones)):
            if len(gdf) > 0:
                pyogrio.write_dataframe(
                    gdf, out_path, layer=layer, driver="GPKG", append=True
                )
        
        lines_len = lines["length_m"].sum() / 1e3 if len(lines) > 0 else 0
        zones_area = zones["area_m2"].sum() / 1e4 if len(zones) > 0 else 0
        print(
            f"  {h} yr{v}: {len(lines)} lines ({lines_len:.1f} km), "
            f"{len(zones)} zone polygons ({zones_area:.1f} ha)"
        )
    
    elapsed = time.time() - started
    print(f"Wrote {out_path} ({elapsed:.0f} s)")
    
    # Optimize GeoPackage for better compatibility with ArcGIS and other tools
    print("  Optimizing GeoPackage...")
    optimize_gpkg(out_path)


# ============================================================================
# MAIN
# ============================================================================


if __name__ == "__main__":
    for region in REGIONS_TO_PROCESS:
        if not (OUT_ROOT / region / CHANGE_NAME).exists():
            print(f"=== {region}: no {CHANGE_NAME}, skipped")
            continue
        try:
            process_region(region)
        except Exception as exc:
            print(f"=== {region} FAILED: {exc!r}")
            import traceback

            traceback.print_exc()

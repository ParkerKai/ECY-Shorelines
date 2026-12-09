"""Point-based buffer method for erosion hazard zones.

This module implements an alternative to segment-based buffering that handles
complex, curving shorelines more effectively by:
  1. Extracting offset points from segment midpoints
  2. Smoothing the point line to remove spikes and self-intersections
  3. Connecting smoothed points to form projected shoreline
  4. Creating zone polygons from current shoreline to projected shoreline

Key advantages over segment buffering:
  - Handles curved shorelines without gaps
  - Preserves original shoreline complexity through point-based approach
  - Smoother projected shorelines with less spiky artifacts
  - Spatially variable retreat maintained (each point has its own offset)
"""

import time
import warnings
from typing import Tuple

import geopandas as gpd
import numpy as np
import shapely
from scipy.interpolate import UnivariateSpline
from scipy.signal import savgol_filter
from shapely.geometry import LineString, Polygon

# Point buffer smoothing parameters
SMOOTH_WINDOW_M = 11.0  # Smoothing window in meters (default: 11m = 11 segments)
SIMPLIFY_TOLERANCE_M = 0.5  # Tolerance for line simplification (m)
MIN_POINTS_FOR_SMOOTH = 5  # Minimum points needed to apply smoothing
MAX_SMOOTH_ITERATIONS = 3  # Max iterations for self-intersection fixing
SPLINE_SMOOTHING_FACTOR = 10.0  # Smoothing factor for spline method


def extract_midpoint_offset_points(segments):
    """Extract offset points from segment midpoints with retreat values.
    
    For each segment, computes:
    - Midpoint of the segment
    - Perpendicular offset by retreat value
    
    Args:
        segments: GeoDataFrame with:
            - geometry: LineString segments (1m each)
            - retreat_<H>yr_<V>_m: retreat value per segment
            - tangent_x, tangent_y: perpendicular direction (normalized)
            - piece_id: grouping identifier
            - measure_m: along-shore position
    
    Returns:
        dict mapping (horizon, variant) → array of shape (N, 2) with offset points
        and dict mapping (horizon, variant) → array of retreat values per point
    """
    
    if len(segments) == 0:
        return {}, {}
    
    offset_points_dict = {}
    retreat_values_dict = {}
    
    for col in segments.columns:
        # Find all retreat columns
        if not col.startswith("retreat_"):
            continue
        
        # Parse column name: "retreat_<H>yr_<V>_m" or "retreat_<H>yr_<V>_sm"
        parts = col.replace("retreat_", "").replace("_m", "").split("yr")
        if len(parts) != 2:
            continue
        
        h_str = parts[0]
        v_str = "_" + parts[1] if parts[1] else ""
        
        try:
            horizon = int(h_str)
        except ValueError:
            continue
        
        variant = ""
        for v_key in ["", "_sm"]:
            if col == f"retreat_{h_str}yr{v_key}_m":
                variant = v_key
                break
        
        key = (horizon, variant)
        
        # Extract segment coordinates and retreat values
        geoms = segments.geometry.values
        retreat_vals = segments[col].values
        perp_xs = segments["tangent_x"].values
        perp_ys = segments["tangent_y"].values
        
        # Compute midpoints and offset them
        offset_pts = []
        retreat_out = []
        
        for idx in range(len(segments)):
            geom = geoms[idx]
            retreat_m = retreat_vals[idx]
            
            if geom.geom_type != "LineString" or len(geom.coords) < 2:
                continue
            
            # Midpoint of segment
            coords = np.array(geom.coords)
            midpoint = (coords[0] + coords[-1]) / 2.0
            
            # Perpendicular direction (pointing seaward)
            perp_x = perp_xs[idx]
            perp_y = perp_ys[idx]
            
            # Normalize perpendicular
            perp_norm = np.sqrt(perp_x**2 + perp_y**2)
            if perp_norm < 1e-6:
                # Invalid perpendicular, skip this segment
                continue
            
            perp_x /= perp_norm
            perp_y /= perp_norm
            
            # Offset: retreat positive (erosion) → offset LANDWARD (-perp direction)
            #         retreat negative (accretion) → offset SEAWARD (+perp direction)
            # This is equivalent to: offset_point = midpoint - perp * retreat_m
            offset_direction = -np.array([perp_x, perp_y])
            offset_pt = midpoint + offset_direction * retreat_m
            
            offset_pts.append(offset_pt)
            retreat_out.append(retreat_m)
        
        if offset_pts:
            offset_points_dict[key] = np.array(offset_pts)
            retreat_values_dict[key] = np.array(retreat_out)
    
    return offset_points_dict, retreat_values_dict


def smooth_points_savitzky_golay(points, segment_length_m=1.0, window_m=SMOOTH_WINDOW_M):
    """Smooth points using Savitzky-Golay filter (preserves sharp features).
    
    Applies separate smoothing to x and y coordinates.
    
    Args:
        points: array of shape (N, 2) with [x, y] coordinates
        segment_length_m: average distance between points (m)
        window_m: smoothing window size (m)
    
    Returns:
        Smoothed points array of same shape, or original if smoothing fails
    """
    
    if len(points) < MIN_POINTS_FOR_SMOOTH:
        return points
    
    # Compute window size in number of points
    window_pts = max(MIN_POINTS_FOR_SMOOTH, int(np.round(window_m / segment_length_m)))
    
    # Ensure window is odd
    if window_pts % 2 == 0:
        window_pts += 1
    
    # Window cannot exceed number of points
    if window_pts > len(points):
        window_pts = len(points) if len(points) % 2 == 1 else len(points) - 1
    
    if window_pts < 3:
        return points
    
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Apply Savitzky-Goyal filter to x and y separately
            # Using polyorder=3 (cubic) for smooth curves
            polyorder = min(3, window_pts - 1)
            
            x_smooth = savgol_filter(points[:, 0], window_pts, polyorder)
            y_smooth = savgol_filter(points[:, 1], window_pts, polyorder)
            
            return np.column_stack([x_smooth, y_smooth])
    
    except Exception as e:
        # If smoothing fails, return original
        print(f"      Warning: Savitzky-Golay smoothing failed: {e}")
        return points


def smooth_points_spline(points, measure_m=None, smoothing_factor=SPLINE_SMOOTHING_FACTOR):
    """Smooth points using spline interpolation (smooth curves, continuous derivatives).
    
    Args:
        points: array of shape (N, 2) with [x, y] coordinates
        measure_m: array of along-shore positions (optional; uses regular spacing if None)
        smoothing_factor: spline smoothing parameter (larger = smoother)
    
    Returns:
        Smoothed points array of same shape, or original if smoothing fails
    """
    
    if len(points) < MIN_POINTS_FOR_SMOOTH:
        return points
    
    try:
        # Use regular spacing if measure_m not provided
        if measure_m is None:
            measure_m = np.arange(len(points))
        else:
            measure_m = np.asarray(measure_m)
        
        # Ensure measure_m is strictly increasing (required for UnivariateSpline)
        if not np.all(np.diff(measure_m) > 0):
            # If not strictly increasing, use regular spacing
            measure_m = np.arange(len(points))
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            # Create splines for x and y
            # s parameter controls smoothing: larger s = smoother
            spline_x = UnivariateSpline(measure_m, points[:, 0], s=smoothing_factor)
            spline_y = UnivariateSpline(measure_m, points[:, 1], s=smoothing_factor)
            
            # Re-evaluate at original positions
            x_smooth = spline_x(measure_m)
            y_smooth = spline_y(measure_m)
            
            return np.column_stack([x_smooth, y_smooth])
    
    except Exception as e:
        # If spline smoothing fails, return original
        print(f"      Warning: Spline smoothing failed: {e}")
        return points


def fix_self_intersections(line_coords, max_iterations=MAX_SMOOTH_ITERATIONS):
    """Attempt to fix self-intersecting lines through simplification and re-smoothing.
    
    Strategy:
    1. Try simplification (Douglas-Peucker)
    2. If still invalid, try stricter smoothing
    
    Args:
        line_coords: array of [x, y] coordinates
        max_iterations: max times to retry with stricter settings
    
    Returns:
        Simplified/smoothed coordinates, or original if all attempts fail
    """
    
    # Create line and check validity
    line = LineString(line_coords)
    if line.is_simple:
        return line_coords
    
    print(f"      Warning: Line has self-intersections, attempting fix...", end=" ", flush=True)
    
    for iteration in range(max_iterations):
        # Strategy 1: Simplification with increasing tolerance
        tolerance = SIMPLIFY_TOLERANCE_M * (iteration + 1)
        try:
            simplified = line.simplify(tolerance)
            simplified_coords = np.array(simplified.coords)
            simplified_line = LineString(simplified_coords)
            
            if simplified_line.is_simple and len(simplified_coords) >= 3:
                print(f"fixed with simplification (tol={tolerance:.2f}m)")
                return simplified_coords
        except Exception:
            pass
        
        # Strategy 2: Re-smooth with stricter window
        if iteration > 0:
            try:
                # Use progressively smaller smoothing windows
                window_m = SMOOTH_WINDOW_M / (iteration + 1)
                smoother_coords = smooth_points_savitzky_golay(line_coords, window_m=window_m)
                smoother_line = LineString(smoother_coords)
                
                if smoother_line.is_simple:
                    print(f"fixed with stricter smoothing (window={window_m:.1f}m)")
                    return smoother_coords
            except Exception:
                pass
    
    print("could not fix")
    return line_coords


def points_to_shoreline(offset_points, segments, piece_grouping):
    """Connect and smooth offset points to create projected shoreline.
    
    Args:
        offset_points: array of shape (N, 2) with offset point coordinates
        segments: original GeoDataFrame of segments (for grouping)
        piece_grouping: array of piece_id for each segment
    
    Returns:
        dict mapping piece_id → (measure_m, offset_points, smoothed_points)
    """
    
    if len(offset_points) == 0:
        return {}
    
    # Group offset points by piece
    piece_groups = {}
    for idx in range(len(offset_points)):
        piece_id = piece_grouping[idx]
        
        if piece_id not in piece_groups:
            piece_groups[piece_id] = []
        
        piece_groups[piece_id].append((idx, offset_points[idx]))
    
    result = {}
    
    for piece_id, indices_points in piece_groups.items():
        if len(indices_points) == 0:
            continue
        
        # Extract points in order
        indices, pts = zip(*sorted(indices_points))
        pts_array = np.array(pts)
        
        # Get measure positions from segments for this piece
        if "measure_m" in segments.columns:
            piece_mask = piece_grouping == piece_id
            piece_measures = segments.loc[piece_mask, "measure_m"].values
            # Ensure measures are sorted in the same order as points
            piece_measures = np.array([segments.loc[idx, "measure_m"] for idx in indices])
            
            # Check if measures are strictly increasing (required for spline)
            if not np.all(np.diff(piece_measures) > 0):
                # If not strictly increasing, use regular spacing instead
                piece_measures = None
        else:
            piece_measures = None
        
        # If no valid measures, use regular spacing
        if piece_measures is None:
            piece_measures = np.arange(len(pts_array))
        
        # Apply smoothing (both methods)
        try:
            # Savitzky-Golay smoothing
            pts_smooth_sg = smooth_points_savitzky_golay(pts_array)
            
            # Spline smoothing (if measure positions available)
            pts_smooth_spline = smooth_points_spline(pts_array, piece_measures)
            
            # Check for self-intersections and try to fix
            line_sg = LineString(pts_smooth_sg)
            line_spline = LineString(pts_smooth_spline)
            
            if not line_sg.is_simple:
                pts_smooth_sg = fix_self_intersections(pts_smooth_sg)
            
            if not line_spline.is_simple:
                pts_smooth_spline = fix_self_intersections(pts_smooth_spline)
            
            result[piece_id] = (piece_measures, pts_array, pts_smooth_sg, pts_smooth_spline)
        
        except Exception as e:
            print(f"      Warning: Smoothing failed for piece {piece_id}: {e}")
            result[piece_id] = (piece_measures, pts_array, pts_array, pts_array)
    
    return result


def project_shorelines_point_buffer(segments, intersections, method="spline"):
    """Project shorelines using point-based buffer method.
    
    For each horizon and variant:
    1. Extract offset points from segment midpoints
    2. Smooth points to create smooth projected shoreline per piece
    3. Create zone polygons between current and projected shorelines
    
    Args:
        segments: GeoDataFrame with segment geometries and retreat values
        intersections: unused (for API compatibility)
        method: "savitzky_golay" or "spline" (default: spline for smoother results)
    
    Returns:
        dict mapping (horizon, variant) → (shoreline_gdf, zone_gdf)
        where shorelines are connected smooth lines and zones are polygons
        between current and projected shorelines
    """
    
    if len(segments) == 0:
        return {}
    
    import time
    
    print("  Point-based buffer projection:")
    
    # Extract offset points for all horizons/variants
    offset_points_dict, retreat_values_dict = extract_midpoint_offset_points(segments)
    
    if not offset_points_dict:
        print("    No offset points generated")
        return {}
    
    result = {}
    piece_grouping = segments["piece_id"].values if "piece_id" in segments.columns else np.zeros(len(segments), dtype=int)
    segments_crs = segments.crs
    
    for (horizon, variant), offset_pts in offset_points_dict.items():
        start_hv = time.time()
        print(f"    Processing {horizon}yr{variant}...", end=" ", flush=True)
        
        try:
            # Create smoothed shorelines and zones
            shoreline_parts = points_to_shoreline(offset_pts, segments, piece_grouping)
            
            line_parts = []
            zone_parts = []
            
            for piece_id, (measures, raw_pts, smooth_sg, smooth_spline) in shoreline_parts.items():
                # Use selected smoothing method
                if method == "spline":
                    smooth_pts = smooth_spline
                else:  # savitzky_golay
                    smooth_pts = smooth_sg
                
                # Validate that we have enough points for a LineString (need at least 2)
                if len(smooth_pts) < 2:
                    continue
                
                # Create projected shoreline LineString
                try:
                    projected_line = LineString(smooth_pts)
                except Exception as e:
                    # Skip if LineString creation fails (e.g., single point, invalid coords)
                    continue
                
                # Minimum length filter
                if projected_line.is_empty or projected_line.length < 10.0:
                    continue
                
                line_parts.append(projected_line)
                
                # Create zone polygon from current shoreline to projected shoreline
                # Group current segments by piece to get current shoreline coords
                piece_mask = piece_grouping == piece_id
                piece_segments = segments[piece_mask].copy()
                
                if len(piece_segments) > 0:
                    # Get current shoreline as ordered list of coordinates
                    # Sort by measure to maintain original order
                    if "measure_m" in piece_segments.columns:
                        piece_segments = piece_segments.sort_values("measure_m")
                    
                    current_coords = []
                    for geom in piece_segments.geometry.values:
                        if geom.geom_type == "LineString":
                            current_coords.extend(list(geom.coords))
                    
                    if len(current_coords) >= 3 and len(smooth_pts) >= 3:
                        # Create zone polygon
                        # Ring: current shoreline → projected shoreline (reversed) → close
                        # This ensures counter-clockwise orientation for valid polygon
                        ring_coords = current_coords + list(reversed(smooth_pts))
                        
                        # Ensure the ring is closed
                        if not np.array_equal(ring_coords[0], ring_coords[-1]):
                            ring_coords = ring_coords + [ring_coords[0]]
                        
                        try:
                            zone_poly = Polygon(ring_coords)
                            
                            # Validate polygon
                            if zone_poly.is_valid:
                                # Apply area filter
                                if zone_poly.area >= 5.0:
                                    zone_parts.append(zone_poly)
                            else:
                                # Try to fix invalid polygon
                                zone_poly = shapely.make_valid(zone_poly)
                                if zone_poly.geom_type == "Polygon" and zone_poly.area >= 5.0:
                                    zone_parts.append(zone_poly)
                                elif zone_poly.geom_type == "MultiPolygon":
                                    # Keep largest polygon if multi
                                    largest = max(zone_poly.geoms, key=lambda p: p.area)
                                    if largest.area >= 5.0:
                                        zone_parts.append(largest)
                        except Exception as e:
                            # Skip zones that can't be created
                            pass
            
            # Create output GeoDataFrames
            if line_parts:
                shoreline_gdf = gpd.GeoDataFrame(
                    {"horizon_yr": horizon, "length_m": shapely.length(line_parts)},
                    geometry=line_parts,
                    crs=segments_crs
                )
            else:
                shoreline_gdf = gpd.GeoDataFrame(geometry=[], crs=segments_crs)
            
            if zone_parts:
                zone_gdf = gpd.GeoDataFrame(
                    {"horizon_yr": horizon, "area_m2": shapely.area(zone_parts)},
                    geometry=zone_parts,
                    crs=segments_crs
                )
            else:
                zone_gdf = gpd.GeoDataFrame(geometry=[], crs=segments_crs)
            
            result[(horizon, variant)] = (shoreline_gdf, zone_gdf)
            
            elapsed = time.time() - start_hv
            print(f"done ({elapsed:.1f}s) - {len(line_parts)} shoreline pieces, {len(zone_parts)} zones")
        
        except Exception as e:
            print(f"error: {e}")
            import traceback
            traceback.print_exc()
    
    return result

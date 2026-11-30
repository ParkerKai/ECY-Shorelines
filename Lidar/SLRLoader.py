"""Spatially variable sea-level rise (SLR) from alongshore segments.

Two datasets define SLR:
  - a shapefile of alongshore segments with an "Id" attribute, and
  - an Excel workbook with one sheet per scenario ("Low", "Intermediate", ...);
    the first column is the segment Id and the other columns are years
    ("x2020", "x2030", ...), in feet.

load_slr_segments() joins them for one scenario and year. From that, either
slr_at_points() returns the SLR of the nearest segment, or slr_sample_points()
returns points along the segments (value in metres) for building an IDW surface
with TransectShorelineChangeContour.build_datum_surface().
"""

import warnings
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

SLR_SEGMENTS_SHP = Path(
    r"N:\SEA\Kai\Data\RSLR\Shoreline_Segments_v2026_11_25"
    r"\WA_RSLR_ShorelineSegments_15-1_Final.shp"
)
SLR_XLSX = Path(
    r"N:\SEA\Kai\Data\RSLR\2026_11_25_FinalDraft_RSLRData"
    r"\WA_FITF_Scenarios_ft_onSegments.xlsx"
)

FT_TO_M = 0.3048


@lru_cache(maxsize=None)
def _read_segments(shp_path):
    return gpd.read_file(shp_path)[["Id", "geometry"]]


@lru_cache(maxsize=None)
def _read_table(xlsx_path, scenario):
    return pd.read_excel(xlsx_path, sheet_name=scenario)


def load_slr_segments(
    scenario, year=2100, crs="EPSG:26910", shp_path=SLR_SEGMENTS_SHP, xlsx_path=SLR_XLSX
):
    """Segments (projected to crs) with the SLR in feet for the scenario sheet and year.

    Segments without a value are dropped; Ids present in only one dataset are warned about.
    """
    segments = _read_segments(shp_path)
    table = _read_table(xlsx_path, scenario)
    id_col = table.columns[0]
    year_col = next((c for c in table.columns if str(c).lstrip("xX") == str(year)), None)
    if year_col is None:
        raise KeyError(f"no {year} column in sheet '{scenario}': {list(table.columns)}")
    values = table[[id_col, year_col]].set_axis(["Id", "slr_ft"], axis=1)
    values["slr_ft"] = pd.to_numeric(values["slr_ft"], errors="coerce")

    no_data = set(segments["Id"]) - set(values.loc[values["slr_ft"].notna(), "Id"])
    no_shape = set(values["Id"]) - set(segments["Id"])
    if no_data:
        warnings.warn(f"shapefile Ids without SLR in '{scenario}': {sorted(no_data)}")
    if no_shape:
        warnings.warn(f"Excel Ids missing from the shapefile: {sorted(no_shape)}")

    out = segments.merge(values, on="Id").dropna(subset=["slr_ft"])
    out = out[out.geometry.notna() & ~out.geometry.is_empty]
    return out.to_crs(crs).reset_index(drop=True)


def slr_at_points(x, y, segments, max_distance_m=None, input_crs=None):
    """SLR (ft) of the nearest segment to each point; NaN beyond max_distance_m.

    x and y are scalars or arrays in input_crs (default: the segments' CRS).
    Distances are in the segments' CRS units, so it must be projected (metres).
    """
    scalar = np.isscalar(x) and np.isscalar(y)
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if input_crs is not None and segments.crs is not None:
        x, y = Transformer.from_crs(input_crs, segments.crs, always_xy=True).transform(x, y)

    out = np.full(x.shape, np.nan)
    tree = shapely.STRtree(segments.geometry.values)
    pts = shapely.points(x, y)
    pi, si = tree.query_nearest(pts, max_distance=max_distance_m, all_matches=False)
    out[pi] = segments["slr_ft"].to_numpy()[si]
    return float(out[0]) if scalar else out


def slr_on_stations(stations, scenario, years, max_distance_m=None, prefix="M2"):
    """Nearest-segment SLR (metres) at each station for several years.

    Returns a DataFrame indexed like stations with columns f"{prefix}_{year}".
    """
    out = {}
    for year in years:
        segments = load_slr_segments(scenario, year, crs=stations.crs)
        slr_ft = slr_at_points(
            stations.geometry.x.to_numpy(),
            stations.geometry.y.to_numpy(),
            segments,
            max_distance_m=max_distance_m,
        )
        out[f"{prefix}_{year}"] = (slr_ft * FT_TO_M).round(3)
    return pd.DataFrame(out, index=stations.index)


def slr_sample_points(segments, spacing_m=1000.0):
    """Points every spacing_m along each segment, with 'datum_z' = SLR in metres.

    The columns match what build_datum_surface() expects of the transect bases.
    """
    geoms, vals = [], []
    for geom, slr_ft in zip(segments.geometry.values, segments["slr_ft"].to_numpy()):
        for line in shapely.get_parts(geom):
            n = max(2, int(np.ceil(line.length / spacing_m)) + 1)
            geoms.extend(shapely.line_interpolate_point(line, np.linspace(0, line.length, n)))
            vals.extend([slr_ft * FT_TO_M] * n)
    return gpd.GeoDataFrame({"datum_z": vals}, geometry=geoms, crs=segments.crs)

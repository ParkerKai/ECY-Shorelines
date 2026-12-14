"""Part 6: coastal squeeze - available habitat elevation range along transects.

For each habitat rule in the rules workbook, select the transects flagged by the
"Habitat Present" pandas query (run on ``transects_ecosystem_hits`` from Part 5) and
measure how much of each transect lies within the habitat's depth range, using
the most recent topobathy DEM and per-transect tidal datums.
"""

import logging
import math
import os
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.crs
import rasterio.transform
import rasterio.windows
import shapely

from config import BarrierConfig
from helpers import safe_write_gpkg

logger = logging.getLogger("barriers_to_migration")

DEM_DIR = r"D:\Data\Lidar_MostRecentDEM_topobathy"
RULES_PATH = r"D:\Data\Habitat\HabitatShiftRules.xlsx"
DATUM_LAYER = "transect_bases_tidal_datums"
KEYS = ["path_id", "sample_id"]
SAMPLE_SPACING_M = 1.0
CHUNK_TRANSECTS = 2000
FT_TO_M = 0.3048

DEPTH_COL = "Relevant habitat requirements (depth)"
HABITAT_COL = "Specific Habitat"
PRESENT_COL = "Habitat Present"

TIDAL_DATUMS = ("MLLW", "MLW", "MTL", "DTL", "LMSL", "MSL", "MHW", "MHHW")

_NUM = r"[+-]?\d+(?:\.\d+)?"
_RANGE_RE = re.compile(
    rf"^\s*'?\s*({_NUM})\s*(?:to|-|\u2013|\u2014)\s*({_NUM})\s*"
    r"(?:(ft|feet|foot|m|meters?|metres?)\s+)?([A-Za-z]+)\s*$",
    re.IGNORECASE,
)


def parse_depth_range(text: object) -> tuple[float, float, str] | None:
    """Parse "-40 to +4.5 ft MLLW" into (min_m, max_m, DATUM); None if unusable."""
    if not isinstance(text, str):
        return None
    m = _RANGE_RE.match(text)
    if not m:
        return None
    lo, hi = float(m.group(1)), float(m.group(2))
    unit = (m.group(3) or "ft").lower()
    datum = m.group(4).upper()
    if datum not in TIDAL_DATUMS:
        return None
    scale = 1.0 if unit.startswith(("m", "met")) else FT_TO_M
    lo, hi = sorted((lo * scale, hi * scale))
    return lo, hi, datum


def read_rules(path: str = RULES_PATH) -> list[dict]:
    """Return habitat rules, skipping rows missing a habitat, range, or present rule."""
    df = pd.read_excel(path, sheet_name=0, header=0)
    # Fall back to the documented column positions (B, D, E) if headers differ.
    cols = {}
    for name, pos in ((HABITAT_COL, 1), (DEPTH_COL, 3), (PRESENT_COL, 4)):
        match = next(
            (c for c in df.columns if str(c).strip().lower() == name.lower()), None
        )
        cols[name] = match if match is not None else df.columns[pos]

    rules = []
    for i, row in df.iterrows():
        habitat = row[cols[HABITAT_COL]]
        depth = row[cols[DEPTH_COL]]
        present = row[cols[PRESENT_COL]]
        if pd.isna(habitat) or pd.isna(depth) or pd.isna(present):
            continue
        if not str(present).strip():
            continue
        parsed = parse_depth_range(depth)
        if parsed is None:
            logger.warning(
                "Part 6: row %d ('%s'): cannot parse depth range %r; skipping.",
                i + 2, habitat, depth,
            )
            continue
        rules.append(
            {
                "habitat": str(habitat).strip(),
                "min_m": parsed[0],
                "max_m": parsed[1],
                "datum": parsed[2],
                "query": str(present).strip(),
            }
        )
    return rules


def _evaluate_rule(df: pd.DataFrame, expr: str) -> np.ndarray:
    """Evaluate a 'Habitat Present' expression written against ``df``.

    Stray apostrophes (Excel text prefixes) before a parenthesis or at the start
    are dropped.
    """
    expr = re.sub(r"'+(?=\s*\()", "", expr.strip().lstrip("'"))
    mask = eval(expr, {"__builtins__": {}, "pd": pd, "np": np}, {"df": df})
    return np.asarray(pd.Series(mask, index=df.index).fillna(False), dtype=bool)


def _rule_columns(expr: str, available) -> list[str]:
    """Columns of ``df`` referenced by a 'Habitat Present' expression."""
    names = re.findall(r"""df\[\s*['"]([^'"]+)['"]\s*\]""", expr)
    names += re.findall(r"\bdf\.([A-Za-z_]\w*)", expr)
    return [c for c in dict.fromkeys(names) if c in available]


def _layer_name(habitat: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "_", habitat).strip("_") or "habitat"


def _sample_dem(src, to_src, xy: np.ndarray) -> np.ndarray:
    """Nearest-cell DEM values at xy (target CRS), reading one window per call."""
    if to_src is not None:
        x, y = to_src.transform(xy[:, 0], xy[:, 1])
        xy = np.column_stack([x, y])
    rows, cols = rasterio.transform.rowcol(src.transform, xy[:, 0], xy[:, 1])
    rows, cols = np.asarray(rows), np.asarray(cols)
    out = np.full(len(xy), np.nan)
    ok = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
    if ok.any():
        # Read in fixed-size tiles so memory is bounded regardless of the
        # spatial extent of the points.
        tile = 2048
        idx = np.flatnonzero(ok)
        tr, tc = rows[idx] // tile, cols[idx] // tile
        key = tr * (src.width // tile + 2) + tc
        order = np.argsort(key, kind="stable")
        idx, key = idx[order], key[order]
        starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        for s, e in zip(starts, np.r_[starts[1:], len(idx)]):
            sel = idx[s:e]
            r0, r1 = rows[sel].min(), rows[sel].max() + 1
            c0, c1 = cols[sel].min(), cols[sel].max() + 1
            window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            arr = src.read(1, window=window)
            out[sel] = arr[rows[sel] - r0, cols[sel] - c0]
    bad = np.isin(out, (-32768.0, -9999.0, -3.4e38))
    if src.nodata is not None:
        bad |= np.isclose(out, src.nodata)
    out[bad] = np.nan
    return out


def _transect_profiles(
    lines: np.ndarray, src, to_src
) -> tuple[list[np.ndarray], np.ndarray]:
    """Elevation samples per transect; each sample represents length/n metres."""
    lengths = shapely.length(lines)
    counts = np.maximum(np.round(lengths / SAMPLE_SPACING_M).astype(int), 1)
    reps = np.repeat(np.arange(len(lines)), counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    frac = (offsets + 0.5) / counts[reps]
    pts = shapely.line_interpolate_point(lines[reps], frac * lengths[reps])
    xy = shapely.get_coordinates(pts)
    z = _sample_dem(src, to_src, xy)
    return np.split(z, np.cumsum(counts)[:-1]), lengths


def _read_datums(datum_gpkg: str) -> pd.DataFrame | None:
    if not os.path.exists(datum_gpkg):
        return None
    try:
        df = gpd.read_file(datum_gpkg, layer=DATUM_LAYER, ignore_geometry=True)
    except Exception as exc:
        logger.warning("Part 6: cannot read %s in %s (%s)", DATUM_LAYER, datum_gpkg, exc)
        return None
    return df.drop_duplicates(KEYS)


def compute_squeeze_and_export(
    transect_layers: dict[str, gpd.GeoDataFrame],
    config: BarrierConfig,
    out_dir: str,
    county_name: str,
    datum_gpkg: str,
    *,
    dem_path: str | None = None,
    rules_path: str = RULES_PATH,
    out_name: str = "transects_squeeze.gpkg",
) -> dict[str, gpd.GeoDataFrame]:
    """Write one layer per habitat with ``<habitat>_available_m`` per transect.

    Each layer is the transects_template (keys + geometry) for the selected
    transects, plus the columns used in the habitat's rule query.
    The attribute is the length (m) of the full transect whose DEM elevation lies
    within the habitat's range relative to the transect's local tidal datum.
    """
    dem_path = dem_path or os.path.join(DEM_DIR, f"{county_name}_dem.tif")
    if not os.path.exists(dem_path):
        logger.warning("%s: skipping Part 6; DEM not found: %s", county_name, dem_path)
        return {}
    datums = _read_datums(datum_gpkg)
    if datums is None:
        logger.warning(
            "%s: skipping Part 6; tidal datums not found: %s", county_name, datum_gpkg
        )
        return {}
    rules = read_rules(rules_path)
    if not rules:
        logger.warning("%s: Part 6 has no usable habitat rules.", county_name)
        return {}

    hits = transect_layers["transects_ecosystem_hits"].reset_index(drop=True)
    hits = hits.merge(datums.drop(columns=["geometry"], errors="ignore"), on=KEYS,
                      how="left", suffixes=("", "_datum"))

    selections: dict[int, pd.Index] = {}
    for n, rule in enumerate(rules):
        try:
            sel = hits.index[_evaluate_rule(hits, rule["query"])]
        except Exception as exc:
            logger.warning(
                "%s: Part 6: habitat '%s' query %r failed (%s); skipping.",
                county_name, rule["habitat"], rule["query"], exc,
            )
            continue
        datum_col = f"{rule['datum']}_navd88_m"
        if datum_col not in hits.columns:
            logger.warning(
                "%s: Part 6: datum column %s missing; skipping '%s'.",
                county_name, datum_col, rule["habitat"],
            )
            continue
        selections[n] = sel

    needed = (
        np.unique(np.concatenate([s.to_numpy() for s in selections.values()]))
        if selections else np.array([], dtype=int)
    )
    if needed.size == 0:
        logger.info("%s: Part 6: no transects matched any habitat rule.", county_name)
        return {}

    # Sample the DEM once per transect needed by any habitat.
    src = rasterio.open(dem_path)
    to_src = (
        None
        if src.crs is None or src.crs == rasterio.crs.CRS.from_user_input(config.target_crs)
        else pyproj.Transformer.from_crs(config.target_crs, src.crs, always_xy=True)
    )
    profiles: dict[int, np.ndarray] = {}
    lengths: dict[int, float] = {}
    try:
        for start in range(0, needed.size, CHUNK_TRANSECTS):
            ids = needed[start : start + CHUNK_TRANSECTS]
            lines = hits.geometry.values[ids]
            prof, lens = _transect_profiles(np.asarray(lines), src, to_src)
            for i, p, ln in zip(ids, prof, lens):
                profiles[i], lengths[i] = p, ln
    finally:
        src.close()

    out_gpkg = os.path.join(out_dir, out_name)
    results: dict[str, gpd.GeoDataFrame] = {}
    first = True
    for n, sel in selections.items():
        rule = rules[n]
        datum_vals = hits.loc[sel, f"{rule['datum']}_navd88_m"].to_numpy(float)
        squeeze = np.full(len(sel), np.nan)
        for k, (i, d) in enumerate(zip(sel.to_numpy(), datum_vals)):
            z = profiles[i]
            if np.isnan(d) or not np.isfinite(z).any():
                continue
            inside = (z >= d + rule["min_m"]) & (z <= d + rule["max_m"])
            squeeze[k] = inside.sum() * lengths[i] / len(z)

        rule_cols = [
            c for c in _rule_columns(rule["query"], hits.columns) if c not in KEYS
        ]
        out = gpd.GeoDataFrame(
            hits.loc[sel, KEYS + rule_cols + ["geometry"]].copy(),
            geometry="geometry",
            crs=hits.crs,
        )
        out[f"{_layer_name(rule['habitat'])}_available_m"] = squeeze
        out["squeeze_datum"] = rule["datum"]
        out["depth_min_m"] = rule["min_m"]
        out["depth_max_m"] = rule["max_m"]
        layer = _layer_name(rule["habitat"])
        safe_write_gpkg(out, out_gpkg, layer, mode="w" if first else "a")
        first = False
        results[layer] = out
        logger.info(
            "%s: Part 6: '%s' %d transects (mean squeeze %.1f m)",
            county_name, rule["habitat"], len(out), np.nanmean(squeeze)
            if np.isfinite(squeeze).any() else math.nan,
        )
    logger.info("Part 6 complete: %s", out_gpkg)
    return results

"""Part 6: coastal squeeze - habitat length available along transects.

For each habitat rule in the rules workbook (HabitatShiftRules.xlsx), select the
transects flagged by the "Habitat Present" pandas query (run on
``transects_ecosystem_hits`` from Part 5). Each transect is sampled every
``SAMPLE_SPACING_M`` from the most recent topobathy DEM, and the habitat length is
the linear distance (m) along the transect whose elevation lies inside the habitat's
depth range, measured relative to the transect's local tidal datum
(``transect_bases_tidal_datums``).

Scenarios
    Every length is computed for the *current* condition and again for each
    ``RSLR_<year>`` column in ``transects_hazards`` (barriers_hazards.gpkg, Part 4),
    where the datum(s) are raised by that relative sea-level rise (feet -> m).

Barrier limit
    Transects run seaward -> origin -> landward with the origin at mid-length. Only
    samples seaward of the first hard-barrier hit (``barrier_hits`` in
    barriers_hard.gpkg, Part 3) count towards a length. Transects with no hit are
    not limited.

Outputs (in the county output folder)
    transects_squeeze.gpkg - one layer per habitat rule, containing the transect
        keys, the columns used by the rule's query, and:
        ``<habitat>_available_m``                 length (m), current datums
        ``<habitat>_available_m_RSLR_<year>``     length (m), datums raised by RSLR
        ``barrier_limited_Current`` / ``barrier_limited_RSLR_<year>``
            1 if, in that scenario, part of the habitat's elevation range lies
            landward of the first barrier hit (so the length was cut short), else 0.
            Each scenario is flagged independently.
        ``barrier_dist_m``    distance (m) from the origin to the first barrier hit
            (null if none), ``squeeze_datum``, ``depth_min_m``, ``depth_max_m``
            (range relative to the datum).
    intertidal.gpkg - layer ``intertidal``: the same measurements for the zone
        between MLLW and MHHW on every transect having both datums
        (``Intertidal_available_m*``, ``barrier_limited_*``, ``barrier_dist_m``,
        ``tidal_range_m``).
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


def _barrier_limited_col(scenario: str) -> str:
    """Column name of the barrier-limited flag; scenario "" is the current condition."""
    return f"barrier_limited_{scenario.lstrip('_') or 'Current'}"


def _read_rslr_and_barriers(
    out_dir: str, hits: pd.DataFrame
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """RSLR (m) per RSLR_<year> column and first-barrier distance (m), aligned to hits.

    RSLR comes from transects_hazards in barriers_hazards.gpkg (feet); the barrier
    distance from barrier_hits in barriers_hard.gpkg (inf where a transect has no hit).
    """
    keys = pd.MultiIndex.from_frame(hits[KEYS])
    rslr: dict[str, np.ndarray] = {}
    path = os.path.join(out_dir, "barriers_hazards.gpkg")
    if os.path.exists(path):
        haz = gpd.read_file(path, layer="transects_hazards", ignore_geometry=True)
        haz = haz.drop_duplicates(KEYS).set_index(KEYS)
        for col in (c for c in haz.columns if re.fullmatch(r"RSLR_\d{4}", c)):
            rslr[col] = haz[col].reindex(keys).to_numpy(float) * FT_TO_M
    else:
        logger.warning("Part 6: %s not found; no sea-level-rise scenarios.", path)

    dist = np.full(len(hits), np.inf)
    path = os.path.join(out_dir, "barriers_hard.gpkg")
    if os.path.exists(path):
        bh = gpd.read_file(path, layer="barrier_hits", ignore_geometry=True)
        first = bh.groupby(KEYS)["dist_m"].min()
        dist = first.reindex(keys).fillna(np.inf).to_numpy(float)
    else:
        logger.warning("Part 6: %s not found; transects not limited by barriers.", path)
    return rslr, dist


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
    """Compute habitat lengths for every rule plus the intertidal zone and write them.

    Args:
        transect_layers: Part 5 output; must contain ``transects_ecosystem_hits``.
        config: Workflow config (target CRS is used to reproject to the DEM).
        out_dir: County output folder; also where Parts 3 and 4 outputs are read from.
        county_name: Used to find the DEM (``<DEM_DIR>/<county>_dem.tif``) and in logs.
        datum_gpkg: GeoPackage holding the ``transect_bases_tidal_datums`` layer.
        dem_path: Override the DEM path.
        rules_path: Habitat rules workbook.
        out_name: File name of the habitat-layer GeoPackage.

    Returns:
        ``{layer name: GeoDataFrame}`` for each habitat and ``"intertidal"``; empty
        if the DEM, datums, or rules are unavailable. See the module docstring for
        the output columns and the barrier-limit logic.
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

    # Intertidal (MLLW..MHHW) is computed for every transect with both datums.
    tide_cols = ["MLLW_navd88_m", "MHHW_navd88_m"]
    if all(c in hits.columns for c in tide_cols):
        tidal_ids = hits.index[hits[tide_cols].notna().all(axis=1)].to_numpy()
    else:
        logger.warning("%s: Part 6: MLLW/MHHW datums missing; no intertidal.", county_name)
        tidal_ids = np.array([], dtype=int)

    needed = np.unique(
        np.concatenate([s.to_numpy() for s in selections.values()] + [tidal_ids])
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
    rslr_m, barrier_dist = _read_rslr_and_barriers(out_dir, hits)
    results: dict[str, gpd.GeoDataFrame] = {}
    first = True
    for n, sel in selections.items():
        rule = rules[n]
        habitat_name = _layer_name(rule["habitat"])
        datum_vals = hits.loc[sel, f"{rule['datum']}_navd88_m"].to_numpy(float)
        # Scenario name -> sea-level rise (m) added to the datum; "" is present day.
        scenarios = {"": np.zeros(len(sel))}
        scenarios.update({f"_{c}": v[sel.to_numpy()] for c, v in rslr_m.items()})
        avail = {s: np.full(len(sel), np.nan) for s in scenarios}
        blocked = {s: np.zeros(len(sel), dtype=int) for s in scenarios}
        for k, i in enumerate(sel.to_numpy()):
            z, length = profiles[i], lengths[i]
            if not np.isfinite(z).any():
                continue
            # Samples sit at (j + 0.5)/n along a seaward -> origin -> landward line;
            # the origin is at mid-length, so the barrier is at length/2 + its distance.
            pos = (np.arange(len(z)) + 0.5) / len(z) * length
            seaward = pos <= length / 2 + barrier_dist[i]
            for s, rise in scenarios.items():
                d = datum_vals[k] + rise[k]
                if np.isnan(d):
                    continue
                inside = (z >= d + rule["min_m"]) & (z <= d + rule["max_m"])
                avail[s][k] = (inside & seaward).sum() * length / len(z)
                blocked[s][k] = int((inside & ~seaward).any())

        rule_cols = [
            c for c in _rule_columns(rule["query"], hits.columns) if c not in KEYS
        ]
        out = gpd.GeoDataFrame(
            hits.loc[sel, KEYS + rule_cols + ["geometry"]].copy(),
            geometry="geometry",
            crs=hits.crs,
        )
        for s in scenarios:
            out[f"{habitat_name}_available_m{s}"] = avail[s]
        for s in scenarios:
            out[_barrier_limited_col(s)] = blocked[s]
        out["barrier_dist_m"] = np.where(
            np.isfinite(barrier_dist[sel.to_numpy()]), barrier_dist[sel.to_numpy()], np.nan
        )
        out["squeeze_datum"] = rule["datum"]
        out["depth_min_m"] = rule["min_m"]
        out["depth_max_m"] = rule["max_m"]
        layer = habitat_name
        squeeze = avail[""]
        safe_write_gpkg(out, out_gpkg, layer, mode="w" if first else "a")
        first = False
        results[layer] = out
        logger.info(
            "%s: Part 6: '%s' %d transects (mean squeeze %.1f m)",
            county_name, rule["habitat"], len(out), np.nanmean(squeeze)
            if np.isfinite(squeeze).any() else math.nan,
        )
    logger.info("Part 6 complete: %s", out_gpkg)

    if tidal_ids.size:
        results["intertidal"] = _export_intertidal(
            hits, tidal_ids, profiles, lengths, rslr_m, barrier_dist, out_dir, county_name
        )
    return results


def _export_intertidal(
    hits: gpd.GeoDataFrame,
    ids: np.ndarray,
    profiles: dict[int, np.ndarray],
    lengths: dict[int, float],
    rslr_m: dict[str, np.ndarray],
    barrier_dist: np.ndarray,
    out_dir: str,
    county_name: str,
) -> gpd.GeoDataFrame:
    """Write intertidal.gpkg: transect length (m) between MLLW and MHHW, seaward of the
    first barrier hit, for present day and each RSLR year (both datums raised)."""
    mllw = hits.loc[ids, "MLLW_navd88_m"].to_numpy(float)
    mhhw = hits.loc[ids, "MHHW_navd88_m"].to_numpy(float)
    scenarios = {"": np.zeros(len(ids))}
    scenarios.update({f"_{c}": v[ids] for c, v in rslr_m.items()})
    avail = {s: np.full(len(ids), np.nan) for s in scenarios}
    blocked = {s: np.zeros(len(ids), dtype=int) for s in scenarios}
    for k, i in enumerate(ids):
        z, length = profiles[i], lengths[i]
        if not np.isfinite(z).any():
            continue
        pos = (np.arange(len(z)) + 0.5) / len(z) * length
        seaward = pos <= length / 2 + barrier_dist[i]
        for s, rise in scenarios.items():
            if np.isnan(rise[k]):
                continue
            inside = (z >= mllw[k] + rise[k]) & (z <= mhhw[k] + rise[k])
            avail[s][k] = (inside & seaward).sum() * length / len(z)
            blocked[s][k] = int((inside & ~seaward).any())

    out = gpd.GeoDataFrame(
        hits.loc[ids, KEYS + ["geometry"]].copy(), geometry="geometry", crs=hits.crs
    )
    for s in scenarios:
        out[f"Intertidal_available_m{s}"] = avail[s]
    for s in scenarios:
        out[_barrier_limited_col(s)] = blocked[s]
    out["barrier_dist_m"] = np.where(
        np.isfinite(barrier_dist[ids]), barrier_dist[ids], np.nan
    )
    out["tidal_range_m"] = mhhw - mllw
    path = os.path.join(out_dir, "intertidal.gpkg")
    safe_write_gpkg(out, path, "intertidal", mode="w")
    logger.info("%s: Part 6: intertidal %d transects: %s", county_name, len(out), path)
    return out

# barriers_to_migration/part4_hazards.py
import logging
import os
import sys

# openpyxl's lxml parser crashes (access violation) after GDAL is loaded in this env
os.environ.setdefault("OPENPYXL_LXML", "False")

import geopandas as gpd
import shapely

from config import BarrierConfig, LayerSpec, normalize_asset_specs
from helpers import ensure_crs, finalize_clean, layer_spec_exists, safe_write_gpkg

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "Lidar"))
from SLRLoader import SLR_SEGMENTS_SHP, SLR_XLSX, load_slr_segments, slr_at_points

logger = logging.getLogger("barriers_to_migration")


def _read_hazard_layer(name: str, spec: LayerSpec, target_crs: str) -> gpd.GeoDataFrame:
    logger.info("Reading hazard layer '%s' from %s", name, spec.path)
    gdf = (
        gpd.read_file(spec.path, layer=spec.layer)
        if spec.layer
        else gpd.read_file(spec.path)
    )
    return finalize_clean(ensure_crs(gdf, target_crs))


def _add_rslr(
    transects_all: gpd.GeoDataFrame,
    barrier_hits: list[gpd.GeoDataFrame],
    scenario: str,
    years: tuple[int, ...],
    target_crs: str,
    county_name: str,
) -> list[str]:
    """Add RSLR_<year> (ft) of the nearest RSLR segment to each transect origin.

    Each barrier-hit layer takes the value of its transect. Returns the new column names.
    """
    cols = []
    keys = list(zip(transects_all["path_id"], transects_all["sample_id"], strict=True))
    # Transects run seaward -> origin -> landward, so the origin is the middle vertex.
    origins = shapely.get_coordinates(
        shapely.get_point(transects_all.geometry.values, 1)
    )
    for year in years:
        col = f"RSLR_{year}"
        segments = load_slr_segments(scenario, year, crs=target_crs)
        transects_all[col] = slr_at_points(origins[:, 0], origins[:, 1], segments).round(3)
        by_key = dict(zip(keys, transects_all[col], strict=True))
        for layer in barrier_hits:
            layer[col] = [
                by_key.get(k, float("nan"))
                for k in zip(layer["path_id"], layer["sample_id"], strict=True)
            ]
        logger.info(
            "%s: RSLR %s %d ranges %.2f-%.2f ft over %d transects.",
            county_name,
            scenario,
            year,
            transects_all[col].min(),
            transects_all[col].max(),
            len(transects_all),
        )
        cols.append(col)
    return cols


def flag_hazard_hits_and_export(
    barrier_layers: dict[str, gpd.GeoDataFrame],
    config: BarrierConfig,
    out_dir: str,
    county_name: str,
    hazard_layers: dict[str, LayerSpec | str | dict],
    *,
    out_name: str = "barriers_hazards.gpkg",
    rslr_scenario: str = "Intermediate",
    rslr_years: tuple[int, ...] = (2060, 2100),
) -> dict[str, gpd.GeoDataFrame]:
    """
    Part 4:
    - Load hazard polygon layers (e.g., CoSMoS overland flooding extents),
      keyed by scenario (e.g. "2050", "2100"). Missing layers are skipped.
    - Emit `BarrierHit_<key>` (barrier hit points) with a 0/1 column
      `Hit_in_<key>`: 1 if the hit point falls inside the hazard polygon.
    - Emit `transects_hazards` (the `transects_template` plus the same
      `Hit_in_<key>` columns and RSLR columns).
    - Append relative sea-level rise columns `RSLR_<year>` (feet, nearest
      RSLR shoreline segment to the transect origin; see Lidar/SLRLoader.py).
      Units, scenario, and sources are written to the layer metadata.
    """
    transects = barrier_layers["transects_template"][
        ["path_id", "sample_id", "geometry"]
    ].copy()
    barrier_hits = barrier_layers["barrier_hits"]

    specs = normalize_asset_specs(hazard_layers or {})
    if not specs:
        logger.warning("%s: no hazard layers supplied; skipping hazard hits.", county_name)

    key_cols = ["path_id", "sample_id"]
    hit_layers: dict[str, gpd.GeoDataFrame] = {}

    for name, spec in specs.items():
        col = f"Hit_in_{name}"
        if not layer_spec_exists(spec.path, spec.layer):
            logger.warning(
                "%s: hazard layer '%s' not found (%s); %s not added.",
                county_name,
                name,
                spec.path,
                col,
            )
            continue
        hazard = _read_hazard_layer(name, spec, config.target_crs)
        layer = barrier_hits.copy()

        if layer.empty or hazard.empty:
            logger.warning(
                "%s: hazard '%s' or barrier_hits is empty; %s set to 0.",
                county_name,
                name,
                col,
            )
            inside_keys: set = set()
        else:
            joined = gpd.sjoin(
                layer[key_cols + ["geometry"]],
                hazard[["geometry"]],
                how="inner",
                predicate="intersects",
            )
            inside_keys = set(
                map(tuple, joined[key_cols].drop_duplicates().to_numpy().tolist())
            )

        layer[col] = [
            int((pid, sid) in inside_keys)
            for pid, sid in zip(layer["path_id"], layer["sample_id"], strict=True)
        ]
        transects[col] = [
            int((pid, sid) in inside_keys)
            for pid, sid in zip(transects["path_id"], transects["sample_id"], strict=True)
        ]
        hit_layers[f"BarrierHit_{name}"] = layer[layer[col] == 1].drop(columns=[col])

        logger.info(
            "%s: %d of %d barrier hits fall within hazard '%s'.",
            county_name,
            int(layer[col].sum()),
            len(layer),
            name,
        )

    rslr_cols = _add_rslr(
        transects,
        list(hit_layers.values()),
        rslr_scenario,
        tuple(rslr_years),
        config.target_crs,
        county_name,
    )
    metadata = {
        "RSLR_columns": ", ".join(rslr_cols),
        "RSLR_units": "feet",
        "RSLR_scenario": rslr_scenario,
        "RSLR_method": "value of the RSLR shoreline segment nearest the transect origin",
        "RSLR_segments_source": str(SLR_SEGMENTS_SHP),
        "RSLR_values_source": str(SLR_XLSX),
    }

    out_gpkg = os.path.join(out_dir, out_name)
    safe_write_gpkg(
        transects, out_gpkg, "transects_hazards", mode="w", layer_metadata=metadata
    )
    for layer_name, layer in hit_layers.items():
        safe_write_gpkg(
            layer, out_gpkg, layer_name, mode="a", layer_metadata=metadata
        )

    logger.info("Part 4 complete: %s", out_gpkg)

    return {
        "transects_hazards": transects,
        "transects_template": barrier_layers["transects_template"],
        **hit_layers,
    }

"""
Barriers to Shoreline Migration
Build barrier hit points by sampling landward transects from a shoreline,
with merged shoreline paths and smoothed transect orientations to prevent crossing
and shore-parallel artifacts. Landward side is determined once per merged path
and applied uniformly to all transects on that path.

Outputs:
- `barrier_hits` (points at hit locations)
- `shoreline_barrier_distance_lines` (shoreline segments with the nearest
    transect hit distance)
- `transects_BarrierHits` and `transects_barriers` (QA layers)

Author: Kai Parker (WA Dept. of Ecology)
Date: 2026-08-05
"""

# ---------------------------
# Import
# ---------------------------
import logging
import os

import geopandas as gpd

from config import PHS_ECOSYSTEMS, BarrierConfig, LayerSpec
from helpers import clear_step_outputs, layer_spec_exists
from part1_trim import trim_and_export
from part2_transects import generate_transects
from part3_barriers import find_barriers_and_export
from part4_hazards import flag_hazard_hits_and_export
from part5_habitats import discover_wetland_layers, tag_habitat_intersections_and_export
from part6_squeeze import compute_squeeze_and_export

# Per-county transects.gpkg holding the tidal datum layer (TransectTidalDatums.py)
DATUM_DIR = r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data\BarriersToMigration\CountyData"

# ---------------------------
# Run steps
# ---------------------------
# Set a step to False to skip it. Skipped steps load their previous outputs from
# the county output folder, so each enabled step needs the earlier steps to have
# been run at least once.

# Note, need to run TransectTidalDatums.py after transects to generate the tidal datum layer.
Run_step1_trim = False
Run_step2_transects = False
Run_step3_barriers = False
Run_step4_hazards = True
Run_step5_habitats = True
Run_step6_squeeze = True

# ---------------------------
# User configuration
# ---------------------------
# county = "jefferson"  # lower case
county_list = [
    "thurston",
    "jefferson",
    "king",
    "kitsap",
    "mason",
    "pierce",
    "skagit",
    "snohomish",
    "clallam",
    "whatcom",
    "island",
    "san_juan",
]


# Projection
TARGET_CRS = "EPSG:26910"  # NAD83 / UTM zone 10N

# Relative sea-level rise appended in Part 4 (sheet of Lidar/SLRLoader.SLR_XLSX, in ft)
RSLR_SCENARIO = "Intermediate"
RSLR_YEARS = (2060, 2100)


logging.basicConfig(
    level=os.environ.get("LOGLEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
cfg = BarrierConfig(
    target_crs=TARGET_CRS,
    spacing_m=2.0,
    max_search_m=150.0,
    snap_tolerance_m=1.0,
    buffer_distance_m=150.0,
    behind_barrier_search_m=6.0,
    behind_barrier_layers=("roads", "rail", "rail_ecopia", "buildings"),
    orientation_smooth_m=30.0,
    max_turn_deg=25.0,
    elev_probe_dists_m=(10, 30, 60),
    elev_margin_min=0.20,
    asset_margin_min=0.20,
    asset_score_delta_min=0.10,
    elev_consistency_dists_m=(30, 60, 120),
    elev_consistency_delta_m=0.25,
)


def _load_layers(
    out_dir: str, gpkg_name: str, layers: list[str] | None = None
) -> dict[str, gpd.GeoDataFrame]:
    """Read previously exported layers (all, or the named ones) from a county GeoPackage."""
    path = os.path.join(out_dir, gpkg_name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found; run the step that creates it first."
        )
    names = layers or gpd.list_layers(path)["name"].astype(str).tolist()
    return {n: gpd.read_file(path, layer=n) for n in names}


def main() -> None:

    for county in county_list:
        # ---------------------------
        # Asset layers
        # ---------------------------
        # Add/remove entries freely: the key becomes the output layer name and the
        # barrier `asset_type` label. `kind` may be "line", "polygon", or "auto".
        ASSET_LAYERS: dict[str, LayerSpec] = {
            "armoring": LayerSpec(
                path=r"D:\Data\Armoring\armoring_ShorelineCondition.shp",
                kind="line",
                landward_weight=2.0,
            ),
            "buildings": LayerSpec(
                path=os.path.join(
                    r"D:\Data\Assets\Unified", f"{county}_buildings_union.gpkg"
                ),
                kind="polygon",
                landward_weight=0.75,
            ),
            "roads": LayerSpec(
                path=os.path.join(r"D:\Data\Assets\OSM", f"{county}_roads.gpkg"),
                layer="osm_lines",
                kind="line",
                landward_weight=1.0,
            ),
            "rail": LayerSpec(
                path=os.path.join(r"D:\Data\Assets\OSM", f"{county}_rail.gpkg"),
                layer="rail_lines",
                kind="line",
                landward_weight=1.5,
            ),
            "levees": LayerSpec(
                path=r"D:\Data\Levees\Levees_combined.gpkg",
                kind="line",
                landward_weight=2.0,
            ),
            "rail_ecopia": LayerSpec(
                path=os.path.join(
                    r"D:\Data\Ecopia_ImperviousPolygons",
                    f"{county}_landuse.gpkg",
                ),
                layer="railroad",
                kind="polygon",
                landward=False,
            ),
            "impervious": LayerSpec(
                path=os.path.join(
                    r"D:\Data\Ecopia_ImperviousPolygons",
                    f"{county}_landuse.gpkg",
                ),
                layer="impervious",
                kind="polygon",
                landward=False,
            ),
        }

        # ---------------------------
        # Output directory
        # ---------------------------
        out_dir = os.path.join(
            # r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data\BarriersToMigration\CountyData",
            r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data\BarriersToMigration\CountyData",
            county,
        )

        # ---------------------------
        # Run all processing stages for the configured county.
        # ---------------------------
        os.makedirs(out_dir, exist_ok=True)
        # Start each enabled step from clean GeoPackages (no stale layers/versions).
        for _step, _enabled in enumerate(
            (
                Run_step1_trim,
                Run_step2_transects,
                Run_step3_barriers,
                Run_step4_hazards,
                Run_step5_habitats,
                Run_step6_squeeze,
            ),
            start=1,
        ):
            if _enabled:
                clear_step_outputs(out_dir, _step)
        if Run_step1_trim:
            county_layers = trim_and_export(
                county_name_lower=county,
                shoreline_path=r"D:\Data\SMU_ConditionSurvey_V1\OpenSourceVersions\ConditionSurvey.shp",
                county_bounds_path=r"D:\Data\GIS_general\CountyBounds.shp",
                asset_layers=ASSET_LAYERS,
                target_crs=TARGET_CRS,
                out_dir=out_dir,
                barrier_config=cfg,
                water_path=r"D:\Data\GIS_general\VisibleSurfaceWater_OpenWater.shp",
            )
        elif Run_step2_transects or Run_step3_barriers:
            county_layers = _load_layers(out_dir, "county_data.gpkg")

        if Run_step2_transects:
            transects = generate_transects(
                county_layers=county_layers,
                config=cfg,
                dem_path=os.path.join(r"D:\Data\DEM_ByCounty", f"{county}_dem"),
                dem_source_crs="EPSG:2927",
                out_dir=out_dir,
                county_name=county,
                asset_layers=ASSET_LAYERS,
            )
        elif Run_step3_barriers:
            transects = _load_layers(
                out_dir, "transects.gpkg", ["transects_all", "transect_bases", "transects_template"]
            )

        if Run_step3_barriers:
            barriers = find_barriers_and_export(
                county_layers=county_layers,
                transect_layers=transects,
                config=cfg,
                out_dir=out_dir,
                county_name=county,
                asset_layers=ASSET_LAYERS,
            )
        elif Run_step4_hazards or Run_step5_habitats:
            barriers = _load_layers(out_dir, "barriers_hard.gpkg", ["barrier_hits"])
            barriers.update(
                _load_layers(out_dir, "transects.gpkg", ["transects_template"])
            )

        # ---------------------------
        # Hazard layers (Part 4)
        # ---------------------------
        # Key becomes the column name suffix: Hit_in_<key>, output BarrierHit_<key>.
        flood_dir = os.path.join(
            r"D:\Data\CoSMoS_Overland_flooding",
            f"{county.capitalize()}_flood_extent",
            f"CoSMoS-PS_flood_extent_projections_1-year_storm_{county.capitalize()}",
        )
        HAZARD_LAYERS: dict[str, LayerSpec] = {
            "2050": LayerSpec(
                path=os.path.join(
                    flood_dir, f"{county.capitalize()}_fldPoly_slr025_rp001.shp"
                ),
                kind="polygon",
            ),
            "2100": LayerSpec(
                path=os.path.join(
                    flood_dir, f"{county.capitalize()}_fldPoly_slr100_rp001.shp"
                ),
                kind="polygon",
            ),
        }

        # Missing hazard layers are skipped inside Part 4 (RSLR is still added).
        tagged_transects = barriers if (Run_step3_barriers or Run_step4_hazards or Run_step5_habitats) else None
        if not Run_step4_hazards:
            if Run_step5_habitats and os.path.exists(
                os.path.join(out_dir, "barriers_hazards.gpkg")
            ):
                tagged_transects = _load_layers(
                    out_dir, "transects.gpkg", ["transects_template"]
                )
        else:
            tagged_transects = flag_hazard_hits_and_export(
                barrier_layers=barriers,
                config=cfg,
                out_dir=out_dir,
                county_name=county,
                hazard_layers=HAZARD_LAYERS,
                rslr_scenario=RSLR_SCENARIO,
                rslr_years=RSLR_YEARS,
            )

        # ---------------------------
        # Habitat layers (Part 5)
        # ---------------------------
        # Each key prefixes the habitat hit, count, and source attribute columns.
        # `path` may be a single-layer file (.shp) or a multi-layer container
        # (.gpkg or an Esri File Geodatabase .gdb folder); for containers set
        # `layer` to the feature class name, e.g.
        #   "eelgrass": LayerSpec(
        #       path=os.path.join(habitat_dir, "Habitats.gdb"),
        #       layer="eelgrass_polygons",
        #       kind="polygon",
        #   ),
        # Set `columns=` (one name or a tuple) to append those attributes from the
        # intersecting feature nearest each transect origin instead of tagging hits.
        habitat_dir = r"D:\Data\Habitat"
        shorezone_gdb = os.path.join(
            habitat_dir, "state_DNR_ShoreZone", "shorezone_themes.gdb"
        )
        shorezone_line = os.path.join(
                    habitat_dir, "state_DNR_ShoreZone", "shorezone.gdb"
                )
        HABITAT_LAYERS: dict[str, LayerSpec] = {
            "shellfish_growing": LayerSpec(
                path=os.path.join(
                    habitat_dir,
                    "commercial shellfish growing area",
                    "growingareas.shp",
                ),
                kind="polygon",
            ),
            "shellfish_harvest": LayerSpec(
                path=os.path.join(
                    habitat_dir,
                    "commercial shellfish harvest",
                    "harvest_sites.shp",
                ),
                kind="auto",
            ),
            "eelgrass": LayerSpec(
                path=os.path.join(
                    habitat_dir, "eelgrass", "generalized_eelgrass_polygons.shp"
                ),
                kind="polygon",
            ),
            "smelt_spawning": LayerSpec(
                path=os.path.join(habitat_dir, "Forage fish", "Smelt_Spawning.shp"),
                kind="line",
            ),
            "natal_estuary": LayerSpec(
                path=os.path.join(
                    habitat_dir, "pocket & natal estuaries", "NatalEstuary.shp"
                ),
                kind="polygon",
            ),
            "pocket_estuaries": LayerSpec(
                path=os.path.join(
                    habitat_dir, "pocket & natal estuaries", "PocketEstuaries.shp"
                ),
                kind="polygon",
            ),
            "recreational_shellfish": LayerSpec(
                path=os.path.join(habitat_dir, "recreational shellfish", "beaches.shp"),
                kind="line",
            ),
            "sasi": LayerSpec(
                path=os.path.join(habitat_dir, "SASI", "SaSI.shp"),
                kind="line",
            ),
            "seal_haulout": LayerSpec(
                path=os.path.join(habitat_dir, "seal haul-out", "sealion_haulout.shp"),
                kind="polygon",
            ),
            # ShoreZone alongshore lines: every transect crosses them, so append
            # the chosen attribute (from the segment nearest the transect origin)
            # rather than tagging a hit. Column name = the dictionary key.
            "shorezone_eelgrass": LayerSpec(
                path=shorezone_gdb, layer="eelline", kind="line", columns="EELGRASS"
            ),
            "shorezone_kelp": LayerSpec(
                path=shorezone_gdb, layer="kelpline", kind="line", columns="ALLKELP"
            ),
            "shorezone_surfgrass": LayerSpec(
                path=shorezone_gdb, layer="surfline", kind="line", columns="SURFGRASS"
            ),
            "shorezone_sargassum": LayerSpec(
                path=shorezone_gdb, layer="sargline", kind="line", columns="SARGASSUM"
            ),
            "shorezone_saltmarsh": LayerSpec(
                path=shorezone_gdb, layer="saltline", kind="line", columns="SALTMARSH"
            ),
            "shorezone_dunegrass": LayerSpec(
                path=shorezone_gdb, layer="graline", kind="line", columns="DUNEGRASS"
            ),
            "shorezone_protection": LayerSpec(
                path=shorezone_gdb, layer="expline", kind="line",                 columns="EXP_CLASS",
                                environmental=True,
            ),
            "shorezone_shoreline": LayerSpec(
                path=shorezone_gdb, layer="shorline", kind="line",                 columns="BC_NAME",
                                environmental=True,
            ),
            "shorezone_substrate": LayerSpec(
                path=shorezone_gdb, layer="subline", kind="line",                 columns="SUBNAME",
                                environmental=True,
            ),
            "ShoreName": LayerSpec(
                path=shorezone_line, layer="szline", kind="line", columns="SHORENAME"
            ),
           "Railroad": LayerSpec(
                path=shorezone_line, layer="szline", kind="line",                 columns="RAILROAD",
                                environmental=True,
                            ),
                            # Condition survey: only these attributes are appended to
                            # transects_environmental.
                            "ConditionSurvey": LayerSpec(
                                path=r"N:\SEA\Kai\Data\Shorelines\ConditionSurvey.shp",
                                kind="line",
                                columns=("Modified", "ModFeature"),
                                environmental=True,
                            ),
                            "LandformsFeederBluffs": LayerSpec(
                                path=r"N:\SEA\Kai\Data\Gis_General\LandformsFeederBluffs.shp",
                                kind="line",
                                columns=("Shoretype", "Landslide", "Toe_Erosio", "CELL_TYP"),
                                environmental=True,
                            ),
                            # WDFW PHS polygons: one 0/1 column per ecode, PHS_<ecosystem>.
                            "PHS": LayerSpec(
                                path=os.path.join(
                                    r"D:\Data\Habitat\WDFWPHSOnTheWebNonSensitiveData",
                                    "PHSOnTheWebNonSensitiveData.gdb",
                                ),
                                layer="WDFWPHSPlusPublicPolygon",
                                kind="polygon",
                                flag_by="eocode",
                                flag_names=PHS_ECOSYSTEMS,
                            ),
        }

        wetlands_path = os.path.join(
            r"N:\SEA\Kai\Data\CCAP\Extracted_Polygons\wetlands",
            f"Wetlands_{county.capitalize()}.gpkg",
        )
        if os.path.exists(wetlands_path):
            HABITAT_LAYERS.update(discover_wetland_layers(wetlands_path))
        else:
            logging.getLogger("barriers_to_migration").warning(
                "%s: wetlands GeoPackage not found: %s", county, wetlands_path
            )

        missing = [
            n
            for n, s in HABITAT_LAYERS.items()
            if not layer_spec_exists(s.path, s.layer)
        ]
        habitat_transects = None
        if Run_step5_habitats:
            if missing:
                logging.getLogger("barriers_to_migration").warning(
                    "%s: skipping Part 5; habitat layer(s) not found: %s",
                    county,
                    ", ".join(missing),
                )
            else:
                habitat_transects = tag_habitat_intersections_and_export(
                    transect_layers=tagged_transects,
                    config=cfg,
                    out_dir=out_dir,
                    county_name=county,
                    habitat_layers=HABITAT_LAYERS,
                )
        elif Run_step6_squeeze:
            habitat_transects = _load_layers(
                out_dir, "transects_habitats.gpkg", ["transects_ecosystem_hits"]
            )

        # ---------------------------
        # Coastal squeeze (Part 6)
        # ---------------------------
        if Run_step6_squeeze and habitat_transects is not None:
            compute_squeeze_and_export(
                transect_layers=habitat_transects,
                config=cfg,
                out_dir=out_dir,
                county_name=county,
                datum_gpkg=os.path.join(DATUM_DIR, county, "transects.gpkg"),
            )

    print("Workflow complete.")


if __name__ == "__main__":
    main()

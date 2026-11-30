"""Transition-to-aquatic shorelines (MHHW, OHW and their sea-level-rise futures), per county.

For each county the most-recent DEM from MostRecentDEM.py (metres, NAVD88) is copied,
converted to a residual against the interpolated MHHW datum surface exactly as in
TransectShorelineChangeContour.py, and contoured at:

  mhhw         0                        (MHHW)
  ohw          OHW_OFFSET_FT            (OHW = MHHW + 1.5 ft)
  future_mhhw  SLR(x, y)                   (MHHW + SLR)
  future_ohw   OHW_OFFSET_FT + SLR(x, y)   (MHHW + 1.5 ft + SLR)

SLR varies along the coast: the segment values for SLR_SCENARIO and SLR_YEAR (see
SLRLoader.py) are interpolated (IDW) into a surface that is subtracted from the MHHW
residual, and the future lines are contoured from that second residual.

Contour pieces shorter than MIN_CONTOUR_LEN_M are dropped. Each county is written to
its own GeoPackage, OUT_DIR / <region>_TransitionToAquatic.gpkg, with one layer per
line type, plus slr_used: points every SLR_OUTPUT_SPACING_M along the current MHHW line
with the SLR (ft and m) applied there.

Requires the datum surface from TransectShorelineChangeContour.py (it is rebuilt from
the transect bases if missing). Run from a terminal.
"""

import shutil
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from osgeo import gdal, ogr

from SLRLoader import load_slr_segments, slr_sample_points
from TransectShorelineChange import CROSSING_DATUM, REGIONS
from TransectShorelineChangeContour import (
    MIN_CONTOUR_LEN_M,
    NODATA,
    OUTPUT_CRS,
    TMP_ROOT,
    build_datum_surface,
    datum_interpolator,
    load_region_geometry,
    load_transects,
    remove_gpkg,
    shoreline_paths,
    to_datum_residual,
)

gdal.UseExceptions()

DEM_ROOT = Path(r"D:\Data\Lidar_MostRecentDEM")
OUT_DIR = Path(r"D:\Data\SLR_Atlas\TransitionToAquatic")

FT_TO_M = 0.3048
OHW_OFFSET_FT = 1.5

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


def process_region(region, slr_segments):
    print(f"\n=== {region} ===")
    started = time.time()
    dem_src = DEM_ROOT / f"{region}_dem.tif"
    if not dem_src.exists():
        print(f"  no {dem_src.name}, skipped")
        return

    paths = shoreline_paths(region)
    if not paths["datum_surface"].exists():
        bases, _ = load_transects(region)
        build_datum_surface(
            bases, load_region_geometry(region).bounds, paths["datum_surface"]
        )

    work = TMP_ROOT / region / "aquatic"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        # The residual overwrites the DEM, so work on a copy.
        dem_path = work / dem_src.name
        shutil.copy(dem_src, dem_path)
        # Copy before the residual overwrites the DEM; the future residual is
        # the MHHW residual minus the SLR surface.
        future_path = work / f"future_{dem_src.name}"
        valid = to_datum_residual(dem_path, 1.0, datum_interpolator(paths["datum_surface"]))
        if valid == 0:
            print("  no valid DEM pixels, skipped")
            return
        shutil.copy(dem_path, future_path)
        slr_path = work / "slr_surface.tif"
        build_datum_surface(
            slr_sample_points(slr_segments, SLR_SAMPLE_SPACING_M),
            load_region_geometry(region).bounds,
            slr_path,
        )
        to_datum_residual(future_path, 1.0, datum_interpolator(slr_path))

        contours = []
        for surface, dem in (("current", dem_path), ("future", future_path)):
            levels = sorted({lv for s, lv in LEVELS_M.values() if s == surface})
            found = contour_levels(dem, work / f"contour_{surface}.gpkg", levels)
            contours.append(found.assign(surface=surface))
        contours = pd.concat(contours, ignore_index=True)
        contours = gpd.GeoDataFrame(contours, geometry="geometry", crs=OUTPUT_CRS)
        contours = contours[contours.geometry.length >= MIN_CONTOUR_LEN_M]
        out_path = OUT_DIR / f"{region}_TransitionToAquatic.gpkg"
        # SQLite locking is unreliable on network shares, so the GeoPackage is
        # built locally and copied to OUT_DIR once complete.
        local_path = work / out_path.name
        write_layers(region, contours, local_path)
        write_slr_used(
            contours, datum_interpolator(slr_path), slr_segments, local_path
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        remove_gpkg(out_path)
        shutil.copy(local_path, out_path)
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


def write_slr_used(contours, slr_interp, slr_segments, out_path):
    """Layer slr_used: points along the current MHHW line with the SLR applied there."""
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
    gdf = gpd.GeoDataFrame(
        {
            "slr_ft": slr_m / FT_TO_M,
            "slr_m": slr_m,
            "segment_id": slr_segments["Id"].to_numpy()[near],
            "slr_scenario": SLR_SCENARIO,
            "slr_year": SLR_YEAR,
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

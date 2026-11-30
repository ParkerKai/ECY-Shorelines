# -*- coding: utf-8 -*-
"""
Created on 05/01/2026

Puts all SLR datasets on consistent alongshore stations (the transect bases of each
county, counties_v4/<county>/transects.gpkg, layer "transect_bases") and plots them.

  M1  : Miller 2018 RSLR (nearest site, RCP 4.5 and RCP 8.5, 50% exceedance)
  CM  : Cosmos level nearest to (rounded up from) M1 RCP 4.5
  FTF : Federal Task Force level nearest to (rounded up from) M1 RCP 4.5
  M2  : new SLR dataset (nearest segment, see Lidar/SLRLoader.py)

Station columns are "<dataset>_<year>" (M1 also carries the RCP, e.g. M1_RCP45_2100),
in metres. Output is one gpkg with one layer per county.

@author: kaparker
    WA Dept. of Ecology
    kaip461@ecy.wa.gov
"""

__author__ = "Kai Parker"
__email__ = "kaip461@ecy.wa.gov"

# ===============================================================================
# Import Modules
# ===============================================================================

import os

# openpyxl's lxml parser crashes (access violation) after GDAL is loaded in this env
os.environ.setdefault("OPENPYXL_LXML", "False")

import re
import sys
from glob import glob

import geopandas as gpd
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shapely

sys.path.insert(0, r"C:\Users\kaip461\GitHub\ECY-Shorelines\Lidar")
from SLRLoader import slr_on_stations

# ===============================================================================
# User Inputs
# ===============================================================================

DIR_MILLER = r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data\SLR\LocalTables"
DIR_COUNTIES = r"N:\SEA\Kai\Data\BarriersToMigration\counties_v4"
COUNTY_BOUNDARIES = r"N:\SEA\Kai\General\WA_County_Boundaries.shp"
OUT_STATIONS = r"N:\SEA\Kai\Data\RSLR\Crosswalk\SLR_stations.gpkg"
DIR_FIG = r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\RSLR\figures\RSLR_SLRPA"

STATION_CRS = "EPSG:26910"
YEARS = [2050, 2100]
PROB_EXCEED = 50  # Miller 2018 probability of exceedance (%)
COMPARE_RCP = "RCP45"  # Miller RCP used for M1 in comparisons and to derive CM / FTF
M2_SCENARIO = "Intermediate"  # sheet of the M2 workbook

COSMOS_LEVELS = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3], dtype=float)
FTF_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3], dtype=float)

PLOT_STRIDE = 10  # plot every Nth station; indistinguishable at map scale and far faster

MILLER_SHEETS = {"RCP45": "RCP 4.5", "RCP85": "RCP 8.5"}
MILLER_COLS = [f"M1_{rcp}_{yr}" for rcp in MILLER_SHEETS for yr in YEARS]


# ===============================================================================
# Functions
# ===============================================================================


def load_RSLR_table(file, sheet, header_row, nrows=16):
    """Miller 2018 table (m) indexed by the center year of each 19 year period."""
    df = pd.read_excel(
        file, sheet_name=sheet, engine="openpyxl", header=header_row, nrows=nrows
    )
    df = df.drop(0).reset_index(drop=True)
    df = df.drop(columns=["Unnamed: 1"], errors="ignore")
    df = df.rename(columns={"19 year period centered on:": "Date"})
    df["Date"] = df["Date"].astype("Int16")
    return df.set_index("Date")


def load_RSLR_location(file):
    """(lon, lat) of a Miller 2018 site from its 'Site Overview' sheet."""
    overview = pd.read_excel(
        file, sheet_name="Site Overview", engine="openpyxl", header=None, nrows=1
    )
    match = re.search(r"([0-9.]+)N,\s*([0-9.]+)W", overview.iloc[0, 0])
    if not match:
        print(f"Coordinates not found in the expected format: {file}")
        return np.nan, np.nan
    return -float(match.group(2)), float(match.group(1))  # West is negative


def ceil_to_grid(vals, grid):
    """Round each value up to the next value in `grid`; values above max(grid) clamp
    to max(grid) and NaNs are preserved. Returns an array (Series if `vals` is one)."""
    grid = np.sort(np.asarray(grid, dtype=float))
    arr = np.asarray(vals, dtype=float)
    out = grid[np.clip(np.searchsorted(grid, arr, side="left"), 0, grid.size - 1)]
    out[np.isnan(arr)] = np.nan
    return pd.Series(out, index=vals.index) if isinstance(vals, pd.Series) else out


def load_miller_sites(directory, years=YEARS, prob=PROB_EXCEED):
    """One row per Miller 2018 site: projected point and M1_<RCP>_<year> (m)."""
    rows = []
    for file in glob(os.path.join(directory, "*.xlsx")):
        lon, lat = load_RSLR_location(file)
        row = {"lon": lon, "lat": lat}
        for tag, sheet in MILLER_SHEETS.items():
            magnitude = load_RSLR_table(file, sheet, header_row=7)[prob]
            x = magnitude.index.to_numpy(dtype=float)
            y = magnitude.to_numpy(dtype=float)
            for yr in years:
                row[f"M1_{tag}_{yr}"] = np.interp(yr, x, y)
        rows.append(row)
    sites = pd.DataFrame(rows)
    return gpd.GeoDataFrame(
        sites.drop(columns=["lon", "lat"]),
        geometry=gpd.points_from_xy(sites["lon"], sites["lat"]),
        crs="EPSG:4326",
    ).to_crs(STATION_CRS)


def build_county_stations(county_dir, sites, sites_tree):
    """Transect bases of one county with M1, CM, FTF and M2 attached (m)."""
    st = gpd.read_file(os.path.join(county_dir, "transects.gpkg"), layer="transect_bases")
    st = st.to_crs(STATION_CRS)
    st.insert(0, "county", os.path.basename(county_dir))

    # M1: nearest Miller site, no distance limit
    _, site_idx = sites_tree.query_nearest(st.geometry.values, all_matches=False)
    st[MILLER_COLS] = sites[MILLER_COLS].to_numpy()[site_idx].round(3)

    # CM, FTF: Miller levels rounded up to the scenario levels
    for yr in YEARS:
        m1 = st[f"M1_{COMPARE_RCP}_{yr}"]
        st[f"CM_{yr}"] = ceil_to_grid(m1, COSMOS_LEVELS).round(2)
        st[f"FTF_{yr}"] = ceil_to_grid(m1, FTF_LEVELS).round(2)

    # M2: nearest segment
    return st.join(slr_on_stations(st, M2_SCENARIO, YEARS, prefix="M2"))


def build_stations():
    """Build all county stations, write one gpkg layer per county, return them combined."""
    os.makedirs(os.path.dirname(OUT_STATIONS), exist_ok=True)
    if os.path.exists(OUT_STATIONS):
        os.remove(OUT_STATIONS)  # layers can't be re-created in an existing gpkg

    sites = load_miller_sites(DIR_MILLER)
    sites_tree = shapely.STRtree(sites.geometry.values)

    county_dirs = sorted(
        d for d in glob(os.path.join(DIR_COUNTIES, "*"))
        if os.path.exists(os.path.join(d, "transects.gpkg"))
    )
    all_stations = []
    for county_dir in county_dirs:
        st = build_county_stations(county_dir, sites, sites_tree)
        st.to_file(OUT_STATIONS, layer=os.path.basename(county_dir), driver="GPKG")
        all_stations.append(st)
        print(f"{os.path.basename(county_dir)}: {len(st)} stations", flush=True)
    print(f"Saved stations to: {OUT_STATIONS}")

    return gpd.GeoDataFrame(
        pd.concat(all_stations, ignore_index=True), geometry="geometry", crs=STATION_CRS
    )


def station_axes(stations, cnty, **subplot_kwargs):
    """Figure/axes with the county basemap and the extent of the stations."""
    fig, axes = plt.subplots(
        sharex=True, sharey=True, constrained_layout=True, squeeze=False, **subplot_kwargs
    )
    minx, miny, maxx, maxy = stations.total_bounds
    pad = 0.02 * max(maxx - minx, maxy - miny)
    for ax in axes.flat:
        cnty.plot(ax=ax, column="JURISDIC_2", cmap="Pastel2",
                  edgecolor="#666", linewidth=0.4, alpha=0.30)
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
    return fig, axes


def scatter_stations(ax, pts, col, norm, cmap):
    return ax.scatter(
        pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy(), c=pts[col].to_numpy(),
        s=0.5, cmap=cmap, norm=norm, linewidths=0, rasterized=True,
    )


def save_fig(fig, name, dpi=200):
    path = os.path.join(DIR_FIG, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to: {path}")


def plot_compare(pts, cnty, year):
    """2x2 map of M1, CM, FTF and M2 for one year with a shared colour scale."""
    panels = [
        (f"M1_{COMPARE_RCP}_{year}", f"Miller (2018) – {year}, {PROB_EXCEED}%"),
        (f"CM_{year}", f"Cosmos – {year} best fit"),
        (f"FTF_{year}", f"Federal Task Force – {year} best fit"),
        (f"M2_{year}", f"M2 ({M2_SCENARIO}) – {year}"),
    ]
    values = pts[[c for c, _ in panels]]
    norm = colors.Normalize(vmin=np.nanmin(values.to_numpy()), vmax=np.nanmax(values.to_numpy()))
    cmap = plt.get_cmap("viridis")

    fig, axes = station_axes(pts, cnty, nrows=2, ncols=2, figsize=(11, 12))
    for ax, (col, title), label in zip(axes.flat, panels, ["(a)", "(b)", "(c)", "(d)"]):
        sc = scatter_stations(ax, pts, col, norm, cmap)
        ax.set_title(title, fontsize=11, pad=6)
        ax.text(0.01, 0.99, label, transform=ax.transAxes, ha="left", va="top",
                fontsize=10, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2))
    cbar = fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.04, pad=0.03)
    cbar.set_label(f"Relative sea-level rise (m) – {year}", fontsize=10)
    save_fig(fig, f"{year}_RSLRcompare.tiff")


def plot_difference(pts, cnty, year):
    """Map of Cosmos minus M2 (cm) for one year."""
    diff = (pts[f"CM_{year}"] - pts[f"M2_{year}"]) * 100
    pts = pts.assign(diff=diff)
    vmax = np.nanmax(np.abs(diff))
    norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, axes = station_axes(pts, cnty, nrows=1, ncols=1, figsize=(6, 7))
    ax = axes[0, 0]
    sc = scatter_stations(ax, pts, "diff", norm, plt.get_cmap("RdBu_r"))
    ax.set_title(f"Difference: Cosmos − M2, {year}", fontsize=11, pad=8)
    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
    cbar.set_label(f"CM_{year} − M2_{year} (cm)", fontsize=10)
    save_fig(fig, f"{year}_CM_minus_M2.tiff")


def plot_county_boxplots(stations):
    """Distribution of M2 SLR by county for each year."""
    data = stations[["county"] + [f"M2_{yr}" for yr in YEARS]].copy()
    data["County"] = data["county"].str.replace("_", " ").str.title()
    order = sorted(data["County"].unique())
    reference_m = {2050: [0.25, 0.5, 1], 2100: [0.5, 1, 1.5, 2]}

    sns.set_theme(style="darkgrid", palette="deep")
    fig, axes = plt.subplots(len(YEARS), 1, figsize=(10, 4 * len(YEARS)), sharex=True)
    for ax, yr in zip(axes, YEARS):
        sns.boxplot(ax=ax, data=data, x="County", y=f"M2_{yr}", order=order,
                    showfliers=False)
        for level in reference_m.get(yr, []):
            ax.axhline(level, color="k", linestyle="--", alpha=0.5)
        ax.set_title(f"Distribution of {yr} M2 RSLR by County")
        ax.set_ylabel("SLR (m)")
        ax.set_xlabel("")
    plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    save_fig(fig, "RSLR_SLR_by_county.tiff")


# ===============================================================================
# Main
# ===============================================================================

if __name__ == "__main__":
    os.makedirs(DIR_FIG, exist_ok=True)

    stations = build_stations()

    cnty = gpd.read_file(COUNTY_BOUNDARIES).to_crs(STATION_CRS)
    pts = stations.iloc[::PLOT_STRIDE]

    plot_compare(pts, cnty, 2100)
    plot_difference(pts, cnty, 2100)
    plot_county_boxplots(stations)

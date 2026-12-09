# -*- coding: utf-8 -*-
"""
Created on 05/01/2026

Puts all SLR datasets on consistent alongshore stations (the transect bases of each
county, counties_v4/<county>/transects.gpkg, layer "transect_bases") and plots them.

  M1  : Miller 2018 RSLR (nearest site, RCP 4.5 and RCP 8.5, 50% exceedance)
  CM  : Cosmos level nearest to (rounded up from) M2
  FTF : Federal Task Force level nearest to (rounded up from) M2
  M2  : new SLR dataset (nearest segment, see Lidar/SLRLoader.py)

Station columns are "<dataset>_<year>" (M1 also carries the RCP, e.g. M1_RCP45_2100),
in metres (plots are in feet). Output is one gpkg with one layer per county.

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
import matplotlib.ticker as mticker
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
DIR_FIG_NEARROUND = r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\RSLR\figures\RSLR_SLRPA\WithNearRounding"

# nearRound: a value within NEAR_ROUND_IN inches above a Cosmos / FTF level is rounded
# down to that level instead of up to the next one
NEAR_ROUND = False
NEAR_ROUND_IN = 2

# NORMAL_ROUND: round to the nearest Cosmos / FTF level (instead of always up).
# Takes precedence over NEAR_ROUND.
NORMAL_ROUND = True
DIR_FIG_ROUND = r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\RSLR\figures\RSLR_SLRPA\Rounding"

if NORMAL_ROUND:
    NEAR_ROUND = False
    DIR_FIG = DIR_FIG_ROUND
    OUT_STATIONS = OUT_STATIONS.replace(".gpkg", "_round.gpkg")
elif NEAR_ROUND:
    DIR_FIG = DIR_FIG_NEARROUND
    OUT_STATIONS = OUT_STATIONS.replace(".gpkg", "_nearRound.gpkg")
NEAR_ROUND_M = NEAR_ROUND_IN * 0.0254 if NEAR_ROUND else 0.0

STATION_CRS = "EPSG:26910"
YEARS = [2050, 2100]
PROB_EXCEED = 50  # Miller 2018 probability of exceedance (%)
COMPARE_RCP = "RCP85"  # Miller RCP used for M1 in comparisons
FT_TO_M = 0.3048
M_TO_FT = 1 / FT_TO_M
M2_SCENARIO = "Intermediate"  # sheet of the M2 workbook
M2_LABEL = "RSLR, 2026"  # name of the M2 dataset in plot titles and labels

COSMOS_LEVELS = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3], dtype=float)
FTF_LEVELS = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3], dtype=float)

PLOT_STRIDE = 10  # plot every Nth station; indistinguishable at map scale and far faster

MILLER_SHEETS = {"RCP45": "RCP 4.5", "RCP85": "RCP 8.5"}
MILLER_COLS = [f"M1_{rcp}_{yr}" for rcp in MILLER_SHEETS for yr in YEARS]


# ===============================================================================
# Functions
# ===============================================================================


def load_RSLR_table(file, sheet, header_row, nrows=16):
    """Miller 2018 table (ft, as in the spreadsheet) indexed by the center year of each 19 year period."""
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


def ceil_to_grid(vals, grid, tol=0.0):
    """Round each value up to the next value in `grid`, except values within `tol` above a
    grid value, which round down to it. Values above max(grid) clamp to max(grid) and
    NaNs are preserved. Returns an array (Series if `vals` is one)."""
    grid = np.sort(np.asarray(grid, dtype=float))
    arr = np.asarray(vals, dtype=float) - tol
    out = grid[np.clip(np.searchsorted(grid, arr, side="left"), 0, grid.size - 1)]
    out[np.isnan(arr)] = np.nan
    return pd.Series(out, index=vals.index) if isinstance(vals, pd.Series) else out


def round_to_grid(vals, grid):
    """Round each value to the nearest value in `grid` (ties go to the lower level).
    Values outside the grid clamp to its ends; NaNs are preserved."""
    grid = np.sort(np.asarray(grid, dtype=float))
    arr = np.asarray(vals, dtype=float)
    out = grid[np.abs(arr[:, None] - grid[None, :]).argmin(axis=1)]
    out[np.isnan(arr)] = np.nan
    return pd.Series(out, index=vals.index) if isinstance(vals, pd.Series) else out


def level_to_grid(vals, grid):
    """Apply the configured rounding option (normal, near, or round up) to `vals`."""
    if NORMAL_ROUND:
        return round_to_grid(vals, grid)
    return ceil_to_grid(vals, grid, NEAR_ROUND_M)


def load_miller_sites(directory, years=YEARS, prob=PROB_EXCEED):
    """One row per Miller 2018 site: projected point and M1_<RCP>_<year> (m)."""
    rows = []
    for file in glob(os.path.join(directory, "*.xlsx")):
        lon, lat = load_RSLR_location(file)
        row = {"lon": lon, "lat": lat}
        for tag, sheet in MILLER_SHEETS.items():
            magnitude = load_RSLR_table(file, sheet, header_row=7)[prob]
            x = magnitude.index.to_numpy(dtype=float)
            y = magnitude.to_numpy(dtype=float) * FT_TO_M  # spreadsheet values are in ft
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

    # M2: nearest segment
    st = st.join(slr_on_stations(st, M2_SCENARIO, YEARS, prefix="M2"))

    # CM, FTF: M2 rounded up to the scenario levels
    for yr in YEARS:
        st[f"CM_{yr}"] = level_to_grid(st[f"M2_{yr}"], COSMOS_LEVELS).round(2)
        st[f"FTF_{yr}"] = level_to_grid(st[f"M2_{yr}"], FTF_LEVELS).round(2)
    return st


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
    plt.rcdefaults()  # the seaborn theme set by the boxplots would otherwise restyle the maps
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


def feet_inches_formatter():
    """Tick formatter turning values in ft into e.g. 2' 9"."""
    def fmt(v, _pos):
        inches = int(round(abs(v) * 12))
        return f"{'-' if v < 0 and inches else ''}{inches // 12}' {inches % 12}\""

    return mticker.FuncFormatter(fmt)


def feet_inches_yaxis(ax):
    """Label the y-axis (values in ft) as feet and inches, ticks every 3 or 6 inches."""
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.25 if hi - lo <= 2.5 else 0.5))
    ax.yaxis.set_major_formatter(feet_inches_formatter())


def plot_compare(pts, cnty, year):
    """Side-by-side map of CM and M2 for one year with a shared colour scale."""
    panels = [
        (f"CM_{year}", f"Cosmos – {year} best fit"),
        (f"M2_{year}", f"{M2_LABEL} ({M2_SCENARIO}) – {year}"),
    ]
    pts = pts.assign(**{c: pts[c] * M_TO_FT for c, _ in panels})
    values = pts[[c for c, _ in panels]]
    norm = colors.Normalize(vmin=np.nanmin(values.to_numpy()), vmax=np.nanmax(values.to_numpy()))
    cmap = plt.get_cmap("viridis")

    fig, axes = station_axes(pts, cnty, nrows=1, ncols=2, figsize=(11, 7))
    for ax, (col, title), label in zip(axes.flat, panels, ["(a)", "(b)"]):
        sc = scatter_stations(ax, pts, col, norm, cmap)
        ax.set_title(title, fontsize=11, pad=6)
        ax.text(0.01, 0.99, label, transform=ax.transAxes, ha="left", va="top",
                fontsize=10, fontweight="bold",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2))
    cbar = fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.04, pad=0.03)
    cbar.set_label(f"Relative sea-level rise (ft) – {year}", fontsize=10)
    save_fig(fig, f"{year}_RSLRcompare.tiff")


def plot_difference(pts, cnty, a, b, title, fname, label, clip_pct=None):
    """Map of column a minus column b (m converted to ft), diverging scale centred on zero.

    clip_pct: if set, the colour scale spans this percentile of |difference| (values beyond
    it take the end colours) instead of the full range.
    """
    diff = (pts[a] - pts[b]) * M_TO_FT
    pts = pts.assign(diff=diff)
    vmax = np.nanmax(np.abs(diff))
    if clip_pct is not None:
        vmax = np.nanpercentile(np.abs(diff), clip_pct)
    norm = colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, axes = station_axes(pts, cnty, nrows=1, ncols=1, figsize=(6, 7))
    ax = axes[0, 0]
    # Spectral has a pale-yellow centre, which stays visible over the grey county fill
    sc = scatter_stations(ax, pts, "diff", norm, plt.get_cmap("Spectral_r"))
    ax.set_title(title, fontsize=11, pad=8)
    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03,
                        extend="both" if clip_pct is not None else "neither")
    cbar.ax.xaxis.set_major_locator(mticker.MultipleLocator(0.5))
    cbar.ax.xaxis.set_major_formatter(feet_inches_formatter())
    cbar.set_label(f"{label} (ft, in)", fontsize=10)
    save_fig(fig, fname)


def county_data(stations):
    """Stations with a tidy county name and, per year, M2 and the Cosmos − M2 error (ft)."""
    data = stations[["county"]].copy()
    data["County"] = data["county"].str.replace("_", " ").str.title()
    for yr in YEARS:
        data[f"M2_{yr}"] = stations[f"M2_{yr}"] * M_TO_FT
        data[f"CM_{yr}"] = stations[f"CM_{yr}"] * M_TO_FT
        data[f"err_{yr}"] = data[f"CM_{yr}"] - data[f"M2_{yr}"]
    return data


FLIERPROPS = dict(marker="o", markersize=2.5, markerfacecolor="0.2", markeredgecolor="none", alpha=0.5)


def plot_county_boxplots(stations, year):
    """Top: M2 RSLR by county with Cosmos levels. Bottom: Cosmos (rounded up) − M2 by county."""
    data = county_data(stations)
    order = sorted(data["County"].unique())
    reference_m = {2050: [0.25], 2100: [0.5, 1]}  # Cosmos levels within the data range
    levels_ft = [m * M_TO_FT for m in reference_m.get(year, [])]

    sns.set_theme(style="darkgrid", palette="deep")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    sns.boxplot(ax=ax1, data=data, x="County", y=f"M2_{year}", order=order,
                flierprops=FLIERPROPS)
    for level in levels_ft:
        ax1.axhline(level, color="k", linestyle="--", alpha=0.5)
    ax1.set_title(f"Distribution of {year} {M2_LABEL} by County")
    lo = min([data[f"M2_{year}"].min()] + levels_ft)
    ax1.set_ylim(lo * 0.95, data[f"M2_{year}"].max() * 1.05)
    feet_inches_yaxis(ax1)
    ax1.set_ylabel("SLR (ft, in)")
    ax1.set_xlabel("")

    sns.boxplot(ax=ax2, data=data, x="County", y=f"err_{year}", order=order,
                flierprops=FLIERPROPS)
    ax2.axhline(0, color="k", linestyle="--", alpha=0.5)
    ax2.set_title(f"{year} error from rounding up to Cosmos level (Cosmos − {M2_LABEL}) by County")
    feet_inches_yaxis(ax2)
    ax2.set_ylabel(f"Cosmos − {M2_LABEL} (ft, in)")
    ax2.set_xlabel("")
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    save_fig(fig, f"RSLR_SLR_by_county_{year}.tiff")


def plot_error_distribution(stations):
    """ECDF of the Cosmos − M2 rounding error over all stations, one panel per year."""
    data = county_data(stations)
    fig, axes = plt.subplots(1, len(YEARS), figsize=(5 * len(YEARS), 4), sharey=True)
    for ax, yr in zip(np.atleast_1d(axes), YEARS):
        err = data[f"err_{yr}"].dropna().sort_values().to_numpy()
        ax.plot(err, np.arange(1, err.size + 1) / err.size * 100, lw=2)
        for q in (50, 90):
            v = np.percentile(err, q)
            ax.axvline(v, color="k", ls="--", alpha=0.5)
            ax.text(v, 5 + (q == 90) * 10, f" P{q} = {v:.2f} ft", fontsize=8)
        ax.set_title(f"{yr}: Cosmos − {M2_LABEL} error")
        ax.set_xlabel(f"Cosmos − {M2_LABEL} (ft)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Stations with error ≤ x (%)")
    fig.tight_layout()
    save_fig(fig, "CM_minus_M2_error_distribution.tiff")


def plot_error_by_level(stations):
    """Error (Cosmos − M2) of the stations assigned to each Cosmos level, with station counts."""
    data = county_data(stations)
    fig, axes = plt.subplots(1, len(YEARS), figsize=(5 * len(YEARS), 4), sharey=True)
    for ax, yr in zip(np.atleast_1d(axes), YEARS):
        d = data.assign(level=data[f"CM_{yr}"].round(2))
        d = d.dropna(subset=[f"err_{yr}"])
        order = sorted(d["level"].unique())
        sns.boxplot(ax=ax, data=d, x="level", y=f"err_{yr}", order=order, flierprops=FLIERPROPS)
        for i, lv in enumerate(order):
            ax.text(i, 1.01, f"n={int((d['level'] == lv).sum())}", ha="center", va="bottom",
                    fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_title(f"{yr}", pad=16)
        ax.set_xlabel("Assigned Cosmos level (ft)")
        ax.set_ylabel(f"Cosmos − {M2_LABEL} (ft, in)")
        feet_inches_yaxis(ax)
    fig.tight_layout()
    save_fig(fig, "CM_minus_M2_error_by_level.tiff")


def save_error_table(stations):
    """Error statistics (ft) by county and year; also printed."""
    data = county_data(stations)
    rows = []
    for yr in YEARS:
        g = data.groupby("County")[f"err_{yr}"]
        t = g.agg(mean="mean", median="median", p90=lambda s: s.quantile(0.9), max="max")
        t["n"] = g.count()
        t.loc["All"] = [data[f"err_{yr}"].mean(), data[f"err_{yr}"].median(),
                        data[f"err_{yr}"].quantile(0.9), data[f"err_{yr}"].max(),
                        data[f"err_{yr}"].count()]
        rows.append(t.round(2).assign(year=yr))
    table = pd.concat(rows).reset_index()
    path = os.path.join(DIR_FIG, "CM_minus_M2_error_by_county.csv")
    table.to_csv(path, index=False)
    print(table.to_string(index=False))
    print(f"Saved table to: {path}")


# ===============================================================================
# Main
# ===============================================================================

if __name__ == "__main__":
    os.makedirs(DIR_FIG, exist_ok=True)

    stations = build_stations()

    cnty = gpd.read_file(COUNTY_BOUNDARIES).to_crs(STATION_CRS)
    pts = stations.iloc[::PLOT_STRIDE]

    plot_compare(pts, cnty, 2100)
    plot_difference(pts, cnty, "M2_2100", f"M1_{COMPARE_RCP}_2100",
                    f"Difference: {M2_LABEL} ({M2_SCENARIO}) − Miller (2018) {COMPARE_RCP}, 2100",
                    "2100_M2_minus_Miller.tiff",
                    f"{M2_LABEL} − Miller (2018) {COMPARE_RCP}, 2100", clip_pct=98)
    for yr in YEARS:
        plot_difference(pts, cnty, f"CM_{yr}", f"M2_{yr}",
                        f"Difference: Cosmos − {M2_LABEL}, {yr}", f"{yr}_CM_minus_M2.tiff",
                        f"Cosmos − {M2_LABEL}, {yr}")
        plot_county_boxplots(stations, yr)
    plot_error_distribution(stations)
    plot_error_by_level(stations)
    save_error_table(stations)

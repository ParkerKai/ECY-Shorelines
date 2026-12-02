"""Plot RSLR from the alongshore segments (see Lidar/SLRLoader.py).

1. Map of all segments coloured by the Intermediate-scenario SLR in 2100.
2. SLR vs year for every scenario at one segment (SEGMENT_ID).
Figures are shown and saved as PNGs to OUT_DIR. Units are feet.
"""

import os
import sys
from glob import glob
from pathlib import Path

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DISABLE_SSL_VERIFY = True  # testing only: skips certificate checks for the tile download

if DISABLE_SSL_VERIFY:
    import requests
    import urllib3

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    _request = requests.Session.request
    requests.Session.request = lambda self, *a, **kw: _request(self, *a, **{**kw, "verify": False})
else:
    try:  # use the Windows certificate store so tile downloads work behind a proxy
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        print("truststore not installed (pip install truststore); basemap download may fail on SSL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Lidar"))
from SLRLoader import FT_TO_M, SLR_XLSX, load_slr_segments  # noqa: E402
from CreateLayer_SLR import (  # noqa: E402
    DIR_MILLER, MILLER_SHEETS, PROB_EXCEED, load_RSLR_location, load_RSLR_table,
)

SEGMENT_ID = 69
MILLER_LOW, MILLER_HIGH = 83, 17  # exceedance % columns bounding the shaded (likely) range
MAP_SCENARIO = "Intermediate"
MAP_YEAR = 2100
OUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Projects\RSLR\figures\NewRSLR_Projections"
)


def draw_map(ax, segments, column, label, title, cmap="plasma", vmin=None, vmax=None):
    """Segments coloured by `column` on a basemap, with north arrow and scale bar."""
    segments.plot(column=column, cmap=cmap, vmin=vmin, vmax=vmax, linewidth=2.5,
                  legend=True, legend_kwds={"label": label, "shrink": 0.6, "pad": 0.02},
                  ax=ax, zorder=3)

    minx, miny, maxx, maxy = segments.total_bounds
    padx, pady = 0.05 * (maxx - minx), 0.05 * (maxy - miny)
    ax.set_xlim(minx - padx, maxx + padx)
    ax.set_ylim(miny - pady, maxy + pady)
    ax.set_aspect("equal")
    try:
        ctx.add_basemap(ax, source=ctx.providers.Esri.WorldGrayCanvas, crs=segments.crs,
                        attribution_size=6)
    except Exception as exc:  # offline or tile server unavailable
        print(f"Basemap not added: {exc}")

    ax.set_axis_off()
    ax.set_title(title, fontsize=13)
    ax.annotate("", xy=(0.93, 0.95), xytext=(0.93, 0.87), xycoords="axes fraction",
                arrowprops=dict(facecolor="black", width=3, headwidth=10))
    ax.text(0.93, 0.96, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=12, fontweight="bold")
    # Web Mercator distances are stretched by 1/cos(lat); correct for the scale bar
    lat = np.radians(46.5)  # approximate mid-latitude of Washington
    bar_m = 50_000
    bar_map = bar_m / np.cos(lat)
    x0, y0 = minx - padx + 0.04 * (maxx - minx), miny - pady + 0.03 * (maxy - miny)
    ax.plot([x0, x0 + bar_map], [y0, y0], color="black", lw=4, zorder=5)
    ax.text(x0 + bar_map / 2, y0, "50 km", ha="center", va="bottom", fontsize=9, zorder=5)


def plot_map(scenario=MAP_SCENARIO, year=MAP_YEAR):
    # Web Mercator matches the web basemap tiles
    segments = load_slr_segments(scenario, year, crs="EPSG:3857")
    fig, ax = plt.subplots(figsize=(8, 10))
    draw_map(ax, segments, "slr_ft", f"SLR (ft), {scenario} {year}",
             f"{scenario} scenario SLR in {year}")
    fig.tight_layout()
    return fig


def miller_site_locations():
    """{workbook path: (lon, lat)} of the Miller (2018) sites, cached since reading is slow."""
    cache = OUT_DIR / "miller_site_locations.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    locations = {f: load_RSLR_location(f) for f in glob(os.path.join(DIR_MILLER, "*.xlsx"))}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(locations, cache)
    return locations


def load_miller_series(segment_id):
    """Miller (2018) series (ft) at the site nearest the segment: (site name, {rcp: Series})."""
    seg = load_slr_segments("Intermediate", MAP_YEAR, crs="EPSG:26910")
    seg = seg[seg["Id"] == segment_id]
    if seg.empty:
        raise ValueError(f"segment Id {segment_id} not found")
    mid = seg.geometry.interpolate(0.5, normalized=True).iloc[0]

    locations = miller_site_locations()
    files = list(locations)
    pts = gpd.GeoSeries(gpd.points_from_xy(*np.array([locations[f] for f in files]).T),
                        crs="EPSG:4326").to_crs("EPSG:26910")
    best = files[int(pts.distance(mid).argmin())]
    tables = {rcp: load_RSLR_table(best, sheet, header_row=7).astype(float) / FT_TO_M
              for rcp, sheet in MILLER_SHEETS.items()}
    return Path(best).stem, tables


def plot_comparison(segment_id=SEGMENT_ID):
    """Updated scenarios at the segment with the nearest Miller (2018) site's series."""
    data = load_segment_series(segment_id)
    site, miller = load_miller_series(segment_id)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for scenario, grp in data.groupby("scenario", sort=False):
        ax.plot(grp["year"], grp["slr_ft"], marker="o", label=f"Updated: {scenario}")
    for (rcp, table), style, shade in zip(miller.items(), ["--", ":"], ["0.35", "0.6"]):
        years = table.index.astype(int)
        ax.fill_between(years, table[MILLER_LOW].to_numpy(), table[MILLER_HIGH].to_numpy(),
                        color=shade, alpha=0.3, lw=0,
                        label=f"Miller 2018: {MILLER_SHEETS[rcp]} {MILLER_LOW}-{MILLER_HIGH}% range")
        ax.plot(years, table[PROB_EXCEED].to_numpy(), style, color="black", lw=2,
                label=f"Miller 2018: {MILLER_SHEETS[rcp]} ({PROB_EXCEED}%)")
    ax.set_title(f"San Juan: updated scenarios vs Miller (2018)\n"
                 f"nearest Miller site: {site}")
    ax.set_xlabel("Year")
    ax.set_ylabel("SLR (ft)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def load_segment_series(segment_id, xlsx_path=SLR_XLSX):
    """Long table (scenario, year, slr_ft) for one segment across all sheets and years."""
    rows = []
    for scenario, table in pd.read_excel(xlsx_path, sheet_name=None).items():
        match = table[table.iloc[:, 0] == segment_id]
        if match.empty:
            continue
        for col in table.columns[1:]:
            year = pd.to_numeric(str(col).lstrip("xX"), errors="coerce")
            value = pd.to_numeric(match.iloc[0][col], errors="coerce")
            if pd.notna(year) and pd.notna(value):
                rows.append((scenario, int(year), float(value)))
    if not rows:
        raise ValueError(f"segment Id {segment_id} not found in {xlsx_path}")
    return pd.DataFrame(rows, columns=["scenario", "year", "slr_ft"])


def plot_segment(segment_id=SEGMENT_ID):
    data = load_segment_series(segment_id)
    fig, ax = plt.subplots(figsize=(8, 5))
    for scenario, grp in data.groupby("scenario", sort=False):
        ax.plot(grp["year"], grp["slr_ft"], marker="o", label=scenario)
    ax.set_title(f"SLR scenarios for San Juan")
    ax.set_xlabel("Year")
    ax.set_ylabel("SLR (ft)")
    ax.grid(alpha=0.3)
    ax.legend(title="Scenario")
    fig.tight_layout()
    return fig



############################ Main ##################################
OUT_DIR.mkdir(parents=True, exist_ok=True)
plot_map().savefig(OUT_DIR / f"SLR_{MAP_SCENARIO}_{MAP_YEAR}_allSegments.png", dpi=200)
plot_comparison().savefig(OUT_DIR / f"SLR_Miller2018_vs_updated_segment{SEGMENT_ID}.png", dpi=200)
plot_segment().savefig(OUT_DIR / f"SLR_allScenarios_segment{SEGMENT_ID}.png", dpi=200)
plt.show()

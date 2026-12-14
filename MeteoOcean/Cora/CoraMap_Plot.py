"""Map CORA wave statistics and 50-year extreme Hs for user-selected region with PyGMT.

Reads CoraMap_Stats.nc written by CoraMap_Process.py (CORA-PAC mesh nodes), grids the
nodes to a regular grid, and draws the same style of map as SalishSeaTidalMaps.py
(shaded-relief land clipped to the GSHHG coastline, contours, cities, rose, scale bar).

Figures (D:\\Data\\Waves\\CoraMap\\Figures)
    CoraMap_MeanWaves_{region}   three panels: mean Hs, mean Tp, circular-mean direction
    CoraMap_Hs50_{region}        50-year return level of Hs (GPD; empirical where GPD is missing)
    CoraMap_MeanExtremes_{region} same three panels, averaged over the declustered POT events in
                                 CoraMap_Extremes_Events.nc instead of the full record

Regions: Washington (full domain), OuterCoast, PugetSound

Run from the CloudProcess conda environment:
    python CoraMap_Plot.py
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path

# Running python.exe without activating the conda env skips its activation scripts, so point GMT at
# Ghostscript (psconvert needs gswin64c.exe, from `conda install -c conda-forge ghostscript`) and
# at the GDAL JP2 plugin (needed to read the 3s SRTM relief tiles) manually.
_LIB = Path(sys.prefix) / "Library"
os.environ["PATH"] = str(_LIB / "bin") + os.pathsep + os.environ["PATH"]
os.environ.setdefault("GDAL_DRIVER_PATH", str(_LIB / "lib" / "gdalplugins"))

import numpy as np
import pygmt

import xarray as xr
from pygmt.params import Box, Position

# GMT's coast -Gc / -Q (start/end land clipping) have no long-form PyGMT aliases.
warnings.filterwarnings("ignore", message="Short-form parameter", category=SyntaxWarning)

DATA_DIR = Path(r"D:\CoraMap")
FIG_DIR = DATA_DIR / "Figures"
STATS_FILE = DATA_DIR / "CoraMap_Stats.nc"
EVENTS_FILE = DATA_DIR / "CoraMap_Extremes_Events.nc"

# Select region: "Washington", "OuterCoast", or "PugetSound" or "NorthWA"
REGION = "PugetSound"

# Region definitions: (lon_min, lon_max, lat_min, lat_max)
REGIONS_EXTENT = {
    "NorthWA": (-124.9, -122.0, 47.0, 49.2),
    "Washington": (-124.9, -122.0, 46.0, 49.2),
    "OuterCoast": (-124.9, -123.5, 46.0, 48.5),
    "PugetSound": (-123.5, -122.0, 47.0, 49.2),
}

# Region subtitles
REGION_SUBTITLES = {
    "NorthWA": "Northern Washington Coast \u2013 NOAA CORA-PAC hindcast, 1979\u20132025",
    "Washington": "Washington Coast and Puget Sound \u2013 NOAA CORA-PAC hindcast, 1979\u20132025",
    "OuterCoast": "Outer Coast \u2013 NOAA CORA-PAC hindcast, 1979\u20132025",
    "PugetSound": "Puget Sound \u2013 NOAA CORA-PAC hindcast, 1979\u20132025",
}

GRID_SPACING = 0.005  # deg, regular grid interpolated from the mesh nodes
SEARCH_RADIUS = "1.5m"  # nearneighbor search radius (arc-minutes), bridges thinned-node gaps
RELIEF_RES = "03s"
NODATA_WATER = "#e6edf2"
CONTOUR_SMOOTH_KM = 2
RETURN_PERIOD = 50
ARROW_SPACING = 0.06  # deg, spacing of direction arrows

MAPS = {
    "Hs_mean": dict(
        title="Mean Significant Wave Height", cbar_label="Mean Hs (m)", cmap="SCM/davos",
        truncate=[0.0, 0.85], reverse=True, cbar_annot=None,
    ),
    "Tp_mean": dict(
        title="Mean Peak Wave Period", cbar_label="Mean Tp (s)", cmap="SCM/lajolla",
        truncate=[0.2, 1.0], cbar_annot=None,
    ),
    "Dir_mean": dict(
        title="Mean Wave Direction (direction waves travel toward)", cbar_label="Circular mean direction (\u00b0 from N)",
        cmap="SCM/romaO", series=[0, 360, 5], cbar_annot=60, contour_interval=0, vectors=True,
    ),
    "Hs50": dict(
        title=f"{RETURN_PERIOD}-Year Significant Wave Height", cbar_label=f"Hs, {RETURN_PERIOD}-yr return level (m)",
        cmap="SCM/batlow", truncate=[0.0, 1.0], cbar_annot=None,
    ),
}

# Same panels as MAPS, but averaged over each node's declustered Hs POT events
MAPS_EXTREMES = {
    "Hs_mean": {**MAPS["Hs_mean"], "title": "Mean Hs of Extreme Events", "cbar_label": "Mean event Hs (m)"},
    "Tp_mean": {**MAPS["Tp_mean"], "title": "Mean Tp of Extreme Events", "cbar_label": "Mean event Tp (s)"},
    "Dir_mean": {
        **MAPS["Dir_mean"], "title": "Mean Direction of Extreme Events (waves travel toward)",
        "cbar_label": "Circular mean event direction (\u00b0 from N)",
    },
}

CITIES = [  # lon, lat, name, label justification, label offset
    (-122.335, 47.606, "Seattle", "LM", "0.15c/0c"),
    (-122.444, 47.253, "Tacoma", "LM", "0.15c/0c"),
    (-122.479, 48.750, "Bellingham", "LM", "0.15c/0c"),
    (-123.430, 48.118, "Port Angeles", "CT", "0c/-0.15c"),
    (-123.366, 48.428, "Victoria", "RM", "-0.15c/0c"),
]
WATER_LABELS = [  # lon, lat, text, angle, font size
    (-124.05, 48.29, "Strait of Juan de Fuca", -13, 8),
    (-122.45, 47.80, "Puget Sound", 78, 7),
]
WATER_FONT = "{size}p,Helvetica-Oblique,white=~0.8p,gray25"


def nice_step(span: float, n: int) -> float:
    """Round span / n to 1, 2 or 5 x 10^k."""
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    return float(mag * min((1, 2, 5, 10), key=lambda m: abs(m - raw / mag)))


def load_fields() -> dict:
    """Per-node arrays: lon, lat and one entry per map key."""
    ds = xr.load_dataset(STATS_FILE)
    rl = ds["return_level_gpd"].sel(rp=RETURN_PERIOD)
    rl = rl.where(rl.notnull(), ds["return_level_emp"].sel(rp=RETURN_PERIOD))
    
    # Invert direction from "from" to "toward" convention (add 180°)
    dir_toward = (ds["Dir_mean"].values + 180.0) % 360.0
    
    return {
        "lon": ds["lon"].values,
        "lat": ds["lat"].values,
        "Hs_mean": ds["Hs_mean"].values,
        "Tp_mean": ds["Tp_mean"].values,
        "Dir_mean": dir_toward,
        "Hs50": rl.values,
    }


def load_event_fields(chunk: int = 1000) -> dict:
    """Per-node means of Hs, Tp and (circular) direction over the declustered POT events."""
    stats = xr.load_dataset(STATS_FILE)
    ev = xr.open_dataset(EVENTS_FILE)
    # the events file has no coordinates, so look up each station's lon/lat in the stats file
    pos = stats.get_index("station").get_indexer(ev.get_index("station"))
    if (pos < 0).any():
        raise ValueError("Stations in the events file are missing from the stats file")

    n = ev.sizes["station"]
    hs, tp, dirn = (np.full(n, np.nan) for _ in range(3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # nodes with no events
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            hs[sl] = np.nanmean(ev["Hs"].isel(station=sl).values, axis=1)
            tp[sl] = np.nanmean(ev["Tp"].isel(station=sl).values, axis=1)
            rad = np.deg2rad(ev["Dir"].isel(station=sl).values.astype("float64"))
            s, c = np.nanmean(np.sin(rad), axis=1), np.nanmean(np.cos(rad), axis=1)
            dirn[sl] = np.rad2deg(np.arctan2(s, c)) % 360.0
    ev.close()

    return {
        "lon": stats["lon"].values[pos],
        "lat": stats["lat"].values[pos],
        "Hs_mean": hs,
        "Tp_mean": tp,
        # CORA direction is "from"; convert to "toward" as in load_fields
        "Dir_mean": (dirn + 180.0) % 360.0,
    }


def filter_region(f: dict, region: str) -> dict:
    """Filter fields to spatial extent of specified region."""
    lon_min, lon_max, lat_min, lat_max = REGIONS_EXTENT[region]
    ok = (
        (f["lon"] >= lon_min) & (f["lon"] <= lon_max) &
        (f["lat"] >= lat_min) & (f["lat"] <= lat_max)
    )
    return {k: v[ok] if isinstance(v, np.ndarray) else v for k, v in f.items()}


def grid_field(f: dict, key: str, region: str, tmp: Path) -> str:
    """Grid one field with GMT nearneighbor and write it to a temporary NetCDF."""
    region_extent = REGIONS_EXTENT[region]
    out = str(tmp / f"{key}.nc")
    ok = np.isfinite(f[key])
    if key == "Dir_mean":
        # interpolate the unit vector, not the angle, so 359 and 1 degrees blend correctly
        rad = np.deg2rad(f[key][ok])
        grids = []
        for comp, fn in (("sin", np.sin), ("cos", np.cos)):
            g = str(tmp / f"{key}_{comp}.nc")
            pygmt.nearneighbor(
                x=f["lon"][ok], y=f["lat"][ok], z=fn(rad), region=region_extent,
                spacing=GRID_SPACING, search_radius=SEARCH_RADIUS, sectors="4+m2", outgrid=g,
            )
            grids.append(xr.load_dataarray(g))
        angle = (np.rad2deg(np.arctan2(grids[0], grids[1])) % 360).astype("float32")
        angle.to_dataset(name="z").to_netcdf(out)
    else:
        pygmt.nearneighbor(
            x=f["lon"][ok], y=f["lat"][ok], z=f[key][ok], region=region_extent,
            spacing=GRID_SPACING, search_radius=SEARCH_RADIUS, sectors="4+m2", outgrid=out,
        )
    return out


def arrow_table(f: dict, region: str):
    """One arrow per ARROW_SPACING cell: lon, lat, Cartesian angle, length (cm)."""
    lon_min, lon_max, lat_min, lat_max = REGIONS_EXTENT[region]
    ok = np.isfinite(f["Dir_mean"])
    lon, lat, d = f["lon"][ok], f["lat"][ok], f["Dir_mean"][ok]
    cell = np.floor((lon - lon_min) / ARROW_SPACING) * 1e5 + np.floor((lat - lat_min) / ARROW_SPACING)
    _, first = np.unique(cell, return_index=True)
    # azimuth (clockwise from north) to GMT Cartesian angle (counter-clockwise from east)
    return np.column_stack([lon[first], lat[first], 90.0 - d[first], np.full(len(first), 0.35)])


def make_cpt(key: str, cfg: dict, f: dict, region: str, tmp: Path):
    """Colour table and contour interval (data-driven unless fixed in cfg)."""
    cpt = str(tmp / f"{key}.cpt")
    if "series" in cfg:
        series, interval = cfg["series"], cfg.get("contour_interval", 0)
    else:
        lo, hi = np.nanpercentile(f[key], [1, 99])
        step = nice_step(hi - lo, 10)
        lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
        series, interval = [lo, hi, step / 10], step
    kwargs = dict(cmap=cfg["cmap"], series=series, continuous=True, background=True, output=cpt)
    if "truncate" in cfg:
        kwargs["truncate"] = cfg["truncate"]
    if cfg.get("reverse"):
        kwargs["reverse"] = True
    pygmt.makecpt(**kwargs)
    return cpt, interval, series


def draw_map(fig, key, cfg, f, relief, region, tmp, land_cpt, full: bool, panel=None):
    region_extent = REGIONS_EXTENT[region]
    grid = grid_field(f, key, region, tmp)
    cpt, interval, series = make_cpt(key, cfg, f, region, tmp)
    annot = cfg.get("cbar_annot") or nice_step(series[1] - series[0], 5)

    fig.basemap(
        region=region_extent, projection="M?" if panel else "M15c",
        frame=[f"WSne+t{cfg['title']}" + (f"+s{REGION_SUBTITLES[region]}" if full else ""), "xa1f0.25", "ya0.5f0.25"],
        **({"panel": panel} if panel else {}),
    )
    fig.coast(water=NODATA_WATER, resolution="full")
    fig.grdimage(grid, cmap=cpt, nan_transparent=True)

    if interval:
        smooth = str(tmp / f"{key}_smooth.nc")
        pygmt.grdfilter(grid, outgrid=smooth, filter=f"g{CONTOUR_SMOOTH_KM}", distance="geo_spherical", nans="preserve")
        fig.grdcontour(
            smooth, levels=interval,
            annotation=f"{interval * 2}+f5.5p,Helvetica-Bold,gray10+gwhite@25+r1p",
            pen=["a0.5p,gray10", "c0.25p,gray15@35"], label_placement="n1", cut=80,
        )

    fig.coast(resolution="full", G="c")
    fig.grdimage(relief, cmap=land_cpt, shading="+a315+nt0.45")
    fig.coast(Q=True)
    fig.coast(shorelines="0.35p,gray30", borders="1/0.8p,gray25,-", lakes=NODATA_WATER, resolution="full")

    if cfg.get("vectors"):
        fig.plot(data=arrow_table(f, region), style="v0.12c+e+a30", pen="0.6p,black", fill="black")

    for lon, lat, name, just, offset in CITIES:
        if region_extent[0] <= lon <= region_extent[1] and region_extent[2] <= lat <= region_extent[3]:
            fig.plot(x=lon, y=lat, style="c0.11c", fill="white", pen="0.6p,black")
            fig.text(
                x=lon, y=lat, text=name, font="6.5p,Helvetica-Bold,black", justify=just, offset=offset,
                fill="white@35", clearance="0.05c/0.03c+tO",
            )
    if full:
        for lon, lat, text, angle, size in WATER_LABELS:
            if region_extent[0] <= lon <= region_extent[1] and region_extent[2] <= lat <= region_extent[3]:
                fig.text(x=lon, y=lat, text=text, angle=angle, font=WATER_FONT.format(size=size))
        fig.directional_rose(position=Position("TL", cstype="inside", offset="0.4c/0.4c"), width="1.2c", fancy=True)
        fig.scalebar(
            length="20k", position=Position("BL", cstype="inside", offset="0.5c/0.6c"), unit=True,
            box=Box(fill="white@20", pen="0.5p,gray50", clearance="0.15c"),
        )
        with fig.inset(position="jTR+o0.2c/0.2c+w3.2c", box="+gwhite+p0.6p,gray30"):
            fig.coast(
                region=[-132, -114, 41, 54], projection="M3.2c", land="gray80", water="aliceblue",
                borders=["1/0.3p,gray40", "2/0.2p,gray60"], shorelines="0.1p,gray50", resolution="low",
            )
            lon_min, lon_max, lat_min, lat_max = region_extent
            fig.plot(
                x=[lon_min, lon_max, lon_max, lon_min, lon_min],
                y=[lat_min, lat_min, lat_max, lat_max, lat_min], pen="1p,red",
            )

    fig.colorbar(
        cmap=cpt,
        position="JBC+o0c/0.9c+w" + ("11c/0.35c+h" if full else "7c/0.3c+h"),
        frame=[f"xa{annot}f{annot / 4:g}+l{cfg['cbar_label']}"],
    )


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}.png"
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


CONFIG = dict(
    FONT_ANNOT_PRIMARY="8p,Helvetica,gray20", FONT_LABEL="9p,Helvetica,gray20",
    FONT_TITLE="13p,Helvetica-Bold,gray10", FONT_SUBTITLE="9p,Helvetica,gray30",
    MAP_FRAME_TYPE="fancy", MAP_FRAME_WIDTH="3p", MAP_TITLE_OFFSET="6p", FORMAT_GEO_MAP="ddd.xF",
)


def get_credit_text(region: str, extremes: bool = False) -> str:
    """Generate credit text for specified region."""
    text = (
        "Data: NOAA CORA (NODD) SWAN waves on the native unstructured mesh, thinned to ~0.01° and "
        "gridded to 0.005°. Direction indicates waves traveling toward (circular mean)."
    )
    if extremes:
        text += " Means are taken over each node's declustered Hs peaks-over-threshold events."
    return text


def main() -> None:
    region = REGION
    
    if region not in REGIONS_EXTENT:
        raise ValueError(f"Invalid region: {region}. Must be one of: {list(REGIONS_EXTENT.keys())}")

    f = load_fields()
    f = filter_region(f, region)
    
    lon_min, lon_max, lat_min, lat_max = REGIONS_EXTENT[region]
    relief = pygmt.datasets.load_earth_relief(resolution=RELIEF_RES, region=(lon_min, lon_max, lat_min, lat_max))
    
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        land_cpt = str(tmp / "land.cpt")
        pygmt.makecpt(cmap="gray", series=[-9000, 3200], output=land_cpt)

        # Figure 1: mean Hs, Tp and direction side by side
        fig = pygmt.Figure()
        with pygmt.config(**CONFIG):
            with fig.subplot(nrows=1, ncols=3, figsize=("33c", "13c"), margins=["0.8c", "0.4c"]):
                for i, key in enumerate(("Hs_mean", "Tp_mean", "Dir_mean")):
                    draw_map(fig, key, MAPS[key], f, relief, region, tmp, land_cpt, full=False, panel=[0, i])
            fig.text(position="BC", text=get_credit_text(region), font="6p,Helvetica,gray35", offset="0c/-2.4c", no_clip=True)
        save(fig, f"CoraMap_MeanWaves_{region}")

        # Figure 2: 50-year Hs, full-detail map
        fig = pygmt.Figure()
        with pygmt.config(**CONFIG):
            draw_map(fig, "Hs50", MAPS["Hs50"], f, relief, region, tmp, land_cpt, full=True)
            fig.text(position="BC", text=get_credit_text(region), font="6p,Helvetica,gray35", offset="0c/-2.45c", no_clip=True)
        save(fig, f"CoraMap_Hs{RETURN_PERIOD}_{region}")

        # Figure 3: mean Hs, Tp and direction over the extreme events
        fe = filter_region(load_event_fields(), region)
        fig = pygmt.Figure()
        with pygmt.config(**CONFIG):
            with fig.subplot(nrows=1, ncols=3, figsize=("33c", "13c"), margins=["0.8c", "0.4c"]):
                for i, key in enumerate(("Hs_mean", "Tp_mean", "Dir_mean")):
                    draw_map(fig, key, MAPS_EXTREMES[key], fe, relief, region, tmp, land_cpt, full=False, panel=[0, i])
            fig.text(
                position="BC", text=get_credit_text(region, extremes=True), font="6p,Helvetica,gray35",
                offset="0c/-2.4c", no_clip=True,
            )
        save(fig, f"CoraMap_MeanExtremes_{region}")


if __name__ == "__main__":
    main()

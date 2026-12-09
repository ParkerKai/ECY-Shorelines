"""Map CORA wave statistics and 50-year extreme Hs for the Salish Sea with PyGMT.

Reads CoraMap_Stats.nc written by CoraMap_Process.py (CORA-PAC mesh nodes), grids the
nodes to a regular grid, and draws the same style of map as SalishSeaTidalMaps.py
(shaded-relief land clipped to the GSHHG coastline, contours, cities, rose, scale bar).

Figures (D:\\Data\\Waves\\CoraMap\\Figures)
    CoraMap_MeanWaves   three panels: mean Hs, mean Tp, circular-mean direction
    CoraMap_Hs50        50-year return level of Hs (GPD; empirical where GPD is missing)

Run from the CloudProcess conda environment:
    python CoraMap_Plot.py
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pygmt
import xarray as xr
from pygmt.params import Box, Position

# GMT's coast -Gc / -Q (start/end land clipping) have no long-form PyGMT aliases.
warnings.filterwarnings("ignore", message="Short-form parameter", category=SyntaxWarning)

DATA_DIR = Path(r"D:\Data\Waves\CoraMap")
FIG_DIR = DATA_DIR / "Figures"
STATS_FILE = DATA_DIR / "CoraMap_Stats.nc"
REGION = [-124.85, -122.05, 46.98, 49.38]
GRID_SPACING = 0.005  # deg, regular grid interpolated from the mesh nodes
SEARCH_RADIUS = "1.5m"  # nearneighbor search radius (arc-minutes), bridges thinned-node gaps
RELIEF_RES = "03s"
NODATA_WATER = "#e6edf2"
CONTOUR_SMOOTH_KM = 2
RETURN_PERIOD = 50
ARROW_SPACING = 0.06  # deg, spacing of direction arrows
SUBTITLE = "Salish Sea \u2013 NOAA CORA-PAC hindcast, 1979\u20132025"
CREDIT = (
    "Data: NOAA CORA (NODD) SWAN waves on the native unstructured mesh, thinned to ~0.01\u00b0 and "
    "gridded to 0.005\u00b0. Direction is the direction waves travel toward (circular mean)."
)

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
        title="Mean Wave Direction (waves travelling toward)", cbar_label="Circular mean direction (\u00b0 from N)",
        cmap="SCM/romaO", series=[0, 360, 5], cbar_annot=60, contour_interval=0, vectors=True,
    ),
    "Hs50": dict(
        title=f"{RETURN_PERIOD}-Year Significant Wave Height", cbar_label=f"Hs, {RETURN_PERIOD}-yr return level (m)",
        cmap="SCM/batlow", truncate=[0.0, 1.0], cbar_annot=None,
    ),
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
    return {
        "lon": ds["lon"].values,
        "lat": ds["lat"].values,
        "Hs_mean": ds["Hs_mean"].values,
        "Tp_mean": ds["Tp_mean"].values,
        "Dir_mean": ds["Dir_mean"].values,
        "Hs50": rl.values,
    }


def grid_field(f: dict, key: str, tmp: Path) -> str:
    """Grid one field with GMT nearneighbor and write it to a temporary NetCDF."""
    out = str(tmp / f"{key}.nc")
    ok = np.isfinite(f[key])
    if key == "Dir_mean":
        # interpolate the unit vector, not the angle, so 359 and 1 degrees blend correctly
        rad = np.deg2rad(f[key][ok])
        grids = []
        for comp, fn in (("sin", np.sin), ("cos", np.cos)):
            g = str(tmp / f"{key}_{comp}.nc")
            pygmt.nearneighbor(
                x=f["lon"][ok], y=f["lat"][ok], z=fn(rad), region=REGION,
                spacing=GRID_SPACING, search_radius=SEARCH_RADIUS, sectors="4+m2", outgrid=g,
            )
            grids.append(xr.load_dataarray(g))
        angle = (np.rad2deg(np.arctan2(grids[0], grids[1])) % 360).astype("float32")
        angle.to_dataset(name="z").to_netcdf(out)
    else:
        pygmt.nearneighbor(
            x=f["lon"][ok], y=f["lat"][ok], z=f[key][ok], region=REGION,
            spacing=GRID_SPACING, search_radius=SEARCH_RADIUS, sectors="4+m2", outgrid=out,
        )
    return out


def arrow_table(f: dict):
    """One arrow per ARROW_SPACING cell: lon, lat, Cartesian angle, length (cm)."""
    ok = np.isfinite(f["Dir_mean"])
    lon, lat, d = f["lon"][ok], f["lat"][ok], f["Dir_mean"][ok]
    cell = np.floor((lon - REGION[0]) / ARROW_SPACING) * 1e5 + np.floor((lat - REGION[2]) / ARROW_SPACING)
    _, first = np.unique(cell, return_index=True)
    # azimuth (clockwise from north) to GMT Cartesian angle (counter-clockwise from east)
    return np.column_stack([lon[first], lat[first], 90.0 - d[first], np.full(len(first), 0.35)])


def make_cpt(key: str, cfg: dict, f: dict, tmp: Path):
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


def draw_map(fig, key, cfg, f, relief, tmp, land_cpt, full: bool, panel=None):
    grid = grid_field(f, key, tmp)
    cpt, interval, series = make_cpt(key, cfg, f, tmp)
    annot = cfg.get("cbar_annot") or nice_step(series[1] - series[0], 5)

    fig.basemap(
        region=REGION, projection="M?" if panel else "M15c",
        frame=[f"WSne+t{cfg['title']}" + (f"+s{SUBTITLE}" if full else ""), "xa1f0.25", "ya0.5f0.25"],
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
        fig.plot(data=arrow_table(f), style="v0.12c+e+a30", pen="0.6p,black", fill="black")

    for lon, lat, name, just, offset in CITIES:
        fig.plot(x=lon, y=lat, style="c0.11c", fill="white", pen="0.6p,black")
        fig.text(
            x=lon, y=lat, text=name, font="6.5p,Helvetica-Bold,black", justify=just, offset=offset,
            fill="white@35", clearance="0.05c/0.03c+tO",
        )
    if full:
        for lon, lat, text, angle, size in WATER_LABELS:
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
            fig.plot(
                x=[REGION[0], REGION[1], REGION[1], REGION[0], REGION[0]],
                y=[REGION[2], REGION[2], REGION[3], REGION[3], REGION[2]], pen="1p,red",
            )

    fig.colorbar(
        cmap=cpt,
        position="JBC+o0c/0.9c+w" + ("11c/0.35c+h" if full else "7c/0.3c+h"),
        frame=[f"xa{annot}f{annot / 4:g}+l{cfg['cbar_label']}"],
    )


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"{name}.{ext}"
        fig.savefig(out, dpi=300)
        print(f"wrote {out}")


CONFIG = dict(
    FONT_ANNOT_PRIMARY="8p,Helvetica,gray20", FONT_LABEL="9p,Helvetica,gray20",
    FONT_TITLE="13p,Helvetica-Bold,gray10", FONT_SUBTITLE="9p,Helvetica,gray30",
    MAP_FRAME_TYPE="fancy", MAP_FRAME_WIDTH="3p", MAP_TITLE_OFFSET="6p", FORMAT_GEO_MAP="ddd.xF",
)


def main() -> None:
    f = load_fields()
    relief = pygmt.datasets.load_earth_relief(resolution=RELIEF_RES, region=REGION)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        land_cpt = str(tmp / "land.cpt")
        pygmt.makecpt(cmap="gray", series=[-9000, 3200], output=land_cpt)

        # Figure 1: mean Hs, Tp and direction side by side
        fig = pygmt.Figure()
        with pygmt.config(**CONFIG):
            with fig.subplot(nrows=1, ncols=3, figsize=("33c", "13c"), margins=["0.8c", "0.4c"]):
                for i, key in enumerate(("Hs_mean", "Tp_mean", "Dir_mean")):
                    draw_map(fig, key, MAPS[key], f, relief, tmp, land_cpt, full=False, panel=[0, i])
            fig.text(position="BC", text=CREDIT, font="6p,Helvetica,gray35", offset="0c/-2.4c", no_clip=True)
        save(fig, "CoraMap_MeanWaves")

        # Figure 2: 50-year Hs, full-detail map
        fig = pygmt.Figure()
        with pygmt.config(**CONFIG):
            draw_map(fig, "Hs50", MAPS["Hs50"], f, relief, tmp, land_cpt, full=True)
            fig.text(position="BC", text=CREDIT, font="6p,Helvetica,gray35", offset="0c/-2.45c", no_clip=True)
        save(fig, f"CoraMap_Hs{RETURN_PERIOD}")


if __name__ == "__main__":
    main()

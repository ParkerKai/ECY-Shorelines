"""Map Salish Sea great diurnal tide range (GT) and MHHW (NAVD88) with PyGMT.

Plots the native-resolution grids written by SalishSeaTidalGrids.py (vyperdatum
nwldatum 4.7.0 inputs, clipped to the NOAA VDatum region boundaries): the 0.001 deg
WAcoast00/WAjdfuca14/WApugets13 mosaic with the finer 0.0006 deg WAjdfin00 grid layered
on top. Land is drawn as shaded relief clipped to the GSHHG full-resolution coastline,
which also hides cells that VDatum/vyper extrapolate onshore. Water without VDatum
coverage (e.g. the Canadian Strait of Georgia) is left blank.

Run from the `geoprocessing` conda environment:
    python SalishSeaTidalMaps.py
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pygmt
import rasterio
import xarray as xr
from pygmt.params import Box, Position

# GMT's coast -Gc / -Q (start/end land clipping) have no long-form PyGMT aliases.
warnings.filterwarnings("ignore", message="Short-form parameter", category=SyntaxWarning)

DATA_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\WLs\SalishSea_TidalDatums"
)
FIG_DIR = DATA_DIR / "Figures"
REGION = [-124.85, -122.05, 46.98, 49.38]
PROJECTION = "M15c"
RELIEF_RES = "03s"
NODATA_WATER = "#e6edf2"
CONTOUR_SMOOTH_KM = 2  # Gaussian filter width applied only to the grid used for contours

MAPS = {
    "GT": dict(
        title="Great Diurnal Tide Range (MHHW \u2013 MLLW)",
        cbar_label="Great diurnal range, GT (m)",
        cmap="SCM/batlow",
        truncate=[0.15, 1.0],  # drop the near-black end so contours stay visible
        series=[1.7, 4.5, 0.05],
        cbar_annot=0.2,
        contour_interval=0.1,
        annotation_interval=0.2,
    ),
    "MHHW_NAVD88": dict(
        title="Mean Higher High Water",
        cbar_label="MHHW (m, NAVD88)",
        cmap="SCM/lajolla",
        truncate=[0.2, 1.0],
        series=[1.7, 3.3, 0.05],
        cbar_annot=0.2,
        contour_interval=0.1,
        annotation_interval=0.2,
    ),
}
SUBTITLE = "Salish Sea, U.S. waters \u2013 NOAA VDatum, 1983\u20132001 NTDE"

CITIES = [  # lon, lat, name, label justification, label offset
    (-122.335, 47.606, "Seattle", "LM", "0.15c/0c"),
    (-122.444, 47.253, "Tacoma", "LM", "0.15c/0c"),
    (-122.900, 47.038, "Olympia", "LM", "0.15c/0c"),
    (-122.202, 47.979, "Everett", "RM", "-0.15c/0c"),
    (-122.479, 48.750, "Bellingham", "LM", "0.15c/0c"),
    (-123.430, 48.118, "Port Angeles", "CT", "0c/-0.15c"),
    (-122.760, 48.117, "Port Townsend", "RT", "-0.1c/-0.1c"),
    (-123.366, 48.428, "Victoria", "RM", "-0.15c/0c"),
    (-123.121, 49.283, "Vancouver", "LB", "0.1c/0.1c"),
]
WATER_LABELS = [  # lon, lat, text, angle, font size
    (-124.05, 48.29, "Strait of Juan de Fuca", -13, 9),
    (-122.45, 47.80, "Puget Sound", 78, 8),
    (-123.00, 47.57, "Hood Canal", 62, 7),
    (-122.92, 48.62, "San Juan Is.", 0, 7),
    (-124.68, 47.55, "Pacific Ocean", 90, 9),
    (-123.55, 49.22, "Strait of Georgia", -35, 8),
]
LAND_LABELS = [  # lon, lat, text
    (-123.65, 47.75, "OLYMPIC PENINSULA"),
    (-124.05, 48.85, "VANCOUVER ISLAND"),
    (-122.35, 49.30, "BRITISH COLUMBIA"),
    (-122.30, 48.45, "WASHINGTON"),
]
WATER_FONT = "{size}p,Helvetica-Oblique,white=~0.8p,gray25"
CREDIT = (
    "Data: NOAA VDatum tidal datums via vyperdatum (nwldatum 4.7.0), native 0.001\u00b0 / 0.0006\u00b0 grids; "
    "NAVD88 via GEOID18. Blank water: no VDatum coverage."
)


def grid_path(name: str, tmp: Path) -> str:
    """Copy a GeoTIFF to a temporary NetCDF grid, which GMT reads reliably."""
    with rasterio.open(DATA_DIR / f"{name}.tif") as src:
        z = src.read(1).astype("float32")
        t = src.transform
    # Cell-centre coordinates taken exactly from the geotransform.
    lon = t.c + t.a * (np.arange(z.shape[1]) + 0.5)
    lat = t.f + t.e * (np.arange(z.shape[0]) + 0.5)
    da = xr.DataArray(z[::-1], coords={"lat": lat[::-1], "lon": lon}, dims=("lat", "lon"))
    da.lon.attrs = {"units": "degrees_east", "standard_name": "longitude"}
    da.lat.attrs = {"units": "degrees_north", "standard_name": "latitude"}
    nc = str(tmp / f"{name}.nc")
    da.to_dataset(name="z").to_netcdf(nc)
    return nc


def plot_map(var: str, cfg: dict, relief, tmp: Path) -> None:
    coarse = grid_path(f"SalishSea_{var}_0.001deg", tmp)
    fine = grid_path(f"SalishSea_{var}_WAjdfin00_0.0006deg", tmp)
    cpt = str(tmp / f"{var}.cpt")
    land_cpt = str(tmp / "land.cpt")
    pygmt.makecpt(
        cmap=cfg["cmap"], truncate=cfg["truncate"], series=cfg["series"], continuous=True,
        background=True, output=cpt,
    )
    pygmt.makecpt(cmap="gray", series=[-9000, 3200], output=land_cpt)
    smooth = str(tmp / f"{var}_smooth.nc")
    pygmt.grdfilter(
        coarse, outgrid=smooth, filter=f"g{CONTOUR_SMOOTH_KM}", distance="geo_spherical",
        nans="preserve",
    )

    fig = pygmt.Figure()
    with pygmt.config(
        FONT_ANNOT_PRIMARY="8p,Helvetica,gray20",
        FONT_LABEL="9p,Helvetica,gray20",
        FONT_TITLE="15p,Helvetica-Bold,gray10",
        FONT_SUBTITLE="9p,Helvetica,gray30",
        MAP_FRAME_TYPE="fancy",
        MAP_FRAME_WIDTH="3p",
        MAP_TITLE_OFFSET="6p",
        FORMAT_GEO_MAP="ddd.xF",
    ):
        fig.basemap(
            region=REGION,
            projection=PROJECTION,
            frame=[f"WSne+t{cfg['title']}+s{SUBTITLE}", "xa1f0.25", "ya0.5f0.25"],
        )
        fig.coast(water=NODATA_WATER, resolution="full")

        fig.grdimage(coarse, cmap=cpt, nan_transparent=True)
        fig.grdimage(fine, cmap=cpt, nan_transparent=True)
        fig.grdcontour(
            smooth,
            levels=cfg["contour_interval"],
            annotation=f"{cfg['annotation_interval']}+f5.5p,Helvetica-Bold,gray10+gwhite@25+r1p",
            pen=["a0.5p,gray10", "c0.25p,gray15@35"],
            # Many contours are short pieces across narrow inlets: label each piece once.
            label_placement="n1",
            cut=80,
        )

        # Land relief, clipped to the coastline (hides onshore extrapolated cells).
        fig.coast(resolution="full", G="c")
        fig.grdimage(relief, cmap=land_cpt, shading="+a315+nt0.45")
        fig.coast(Q=True)
        fig.coast(
            shorelines="0.35p,gray30",
            borders="1/0.8p,gray25,-",
            lakes=NODATA_WATER,
            resolution="full",
        )

        for lon, lat, text in LAND_LABELS:
            fig.text(x=lon, y=lat, text=text, font="7p,Helvetica-Bold,gray35")
        for lon, lat, text, angle, size in WATER_LABELS:
            fig.text(x=lon, y=lat, text=text, angle=angle, font=WATER_FONT.format(size=size))
        for lon, lat, name, just, offset in CITIES:
            fig.plot(x=lon, y=lat, style="c0.13c", fill="white", pen="0.7p,black")
            fig.text(
                x=lon, y=lat, text=name, font="7.5p,Helvetica-Bold,black", justify=just,
                offset=offset, fill="white@35", clearance="0.05c/0.03c+tO",
            )

        fig.directional_rose(
            position=Position("TL", cstype="inside", offset="0.4c/0.4c"), width="1.2c", fancy=True,
        )
        fig.scalebar(
            length="20k",
            position=Position("BL", cstype="inside", offset="0.5c/0.6c"),
            unit=True,
            box=Box(fill="white@20", pen="0.5p,gray50", clearance="0.15c"),
        )
        with fig.inset(position="jTR+o0.2c/0.2c+w3.2c", box="+gwhite+p0.6p,gray30"):
            fig.coast(
                region=[-132, -114, 41, 54], projection="M3.2c", land="gray80", water="aliceblue",
                borders=["1/0.3p,gray40", "2/0.2p,gray60"], shorelines="0.1p,gray50", resolution="low",
            )
            fig.plot(
                x=[REGION[0], REGION[1], REGION[1], REGION[0], REGION[0]],
                y=[REGION[2], REGION[2], REGION[3], REGION[3], REGION[2]],
                pen="1p,red",
            )

        fig.colorbar(
            cmap=cpt,
            position="JBC+o0c/0.9c+w11c/0.35c+h",
            frame=[f"xa{cfg['cbar_annot']}f0.05+l{cfg['cbar_label']}"],
        )
        fig.text(
            position="BC", text=CREDIT, font="6p,Helvetica,gray35",
            offset="0c/-2.45c", no_clip=True,
        )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"SalishSea_{var}.{ext}"
        fig.savefig(out, dpi=300)
        print(f"wrote {out}")


def main() -> None:
    relief = pygmt.datasets.load_earth_relief(resolution=RELIEF_RES, region=REGION)
    with tempfile.TemporaryDirectory() as tmp:
        for var, cfg in MAPS.items():
            plot_map(var, cfg, relief, Path(tmp))


if __name__ == "__main__":
    main()

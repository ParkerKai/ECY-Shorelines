"""Compare vyperdatum datum->NAVD88 offsets with the source VDatum 4.8 Puget Sound .gtx grids.

Samples the WApugets13 tidal grids (datum heights relative to LMSL) at random points,
then checks which release of the vyper proj.db reproduces them.
"""

import os
from pathlib import Path

VYPER_GRIDS_DIR = Path(r"D:\Data\VLM\vyper_grids")
VDATUM_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\tools\vdatum\WApugets13_8301"
)
os.environ["VYPER_GRIDS"] = str(VYPER_GRIDS_DIR)
os.environ["PROJ_DATA"] = str(VYPER_GRIDS_DIR)

import numpy as np
import pyproj
from osgeo import gdal

pyproj.datadir.set_data_dir(str(VYPER_GRIDS_DIR))
pyproj.network.set_network_enabled(False)

# NOAA vertical CRS codes per release: nwldatum 3.7.0 / 4.0.0 / 4.7.0.
CODES = {
    "MLLW": {"3.7.0": 24, "4.0.0": 55, "4.7.0": 98},
    "MLW": {"3.7.0": 25, "4.0.0": 56, "4.7.0": 99},
    "MHW": {"3.7.0": 23, "4.0.0": 54, "4.7.0": 97},
    "MHHW": {"3.7.0": 22, "4.0.0": 53, "4.7.0": 96},
}
LMSL = {"3.7.0": 21, "4.0.0": 52, "4.7.0": 95}
N_POINTS = 400
rng = np.random.default_rng(0)


def load(name: str):
    ds = gdal.Open(str(VDATUM_DIR / f"WApugets13_8301_{name}.gtx"))
    band = ds.GetRasterBand(1)
    return ds.GetGeoTransform(), band.ReadAsArray().astype(float), band.GetNoDataValue()


def sample(grid, lon, lat):
    """Bilinear sample; NaN where any of the four surrounding cells is nodata."""
    gt, arr, nodata = grid
    arr = np.where(arr == nodata, np.nan, arr)
    arr = np.where(arr < -80, np.nan, arr)
    fx = (lon % 360 - gt[0]) / gt[1] - 0.5
    fy = (lat - gt[3]) / gt[5] - 0.5
    x0, y0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < arr.shape[1]) & (y0 + 1 < arr.shape[0])
    out = np.full(lon.shape, np.nan)
    x0, y0, fx, fy = x0[ok], y0[ok], fx[ok], fy[ok]
    dx, dy = fx - x0, fy - y0
    out[ok] = (
        arr[y0, x0] * (1 - dx) * (1 - dy)
        + arr[y0, x0 + 1] * dx * (1 - dy)
        + arr[y0 + 1, x0] * (1 - dx) * dy
        + arr[y0 + 1, x0 + 1] * dx * dy
    )
    return out


def vyper_offset(code: int, lon, lat):
    tf = pyproj.Transformer.from_crs(
        f"EPSG:6318+NOAA:{code}", "EPSG:6318+EPSG:5703", always_xy=True
    )
    z = tf.transform(lon, lat, np.zeros_like(lon))[2]
    z = np.asarray(z, dtype=float)
    z[~np.isfinite(z)] = np.nan
    return z


def main() -> None:
    tss = load("tss")
    grids = {d: load(d.lower()) for d in CODES}
    gt = tss[0]
    lon = gt[0] + rng.random(N_POINTS * 20) * tss[1].shape[1] * gt[1] - 360
    lat = gt[3] + rng.random(N_POINTS * 20) * tss[1].shape[0] * gt[5]

    vals = {d: sample(g, lon, lat) for d, g in grids.items()}
    t = sample(tss, lon, lat)
    ok = np.isfinite(t) & np.all([np.isfinite(v) for v in vals.values()], axis=0)
    lon, lat, t = lon[ok][:N_POINTS], lat[ok][:N_POINTS], t[ok][:N_POINTS]
    vals = {d: v[ok][:N_POINTS] for d, v in vals.items()}
    print(f"{len(lon)} sample points with valid VDatum .gtx data")

    # The .gtx tidal grids are datum heights relative to LMSL, so (vyper datum - vyper LMSL)
    # must equal the .gtx value; the geoid/NAVD88 offset cancels in the difference.
    for datum, versions in CODES.items():
        print(f"\n{datum} - LMSL: vyper vs VDatum 4.8 gtx (metres)")
        for ver, code in versions.items():
            d = vyper_offset(code, lon, lat) - vyper_offset(LMSL[ver], lon, lat) - vals[datum]
            good = np.isfinite(d)
            print(
                f"  {ver}: n={good.sum()} bias={d[good].mean():+.4f} "
                f"rmse={np.sqrt(np.mean(d[good] ** 2)):.4f} max={np.abs(d[good]).max():.4f}"
            )


if __name__ == "__main__":
    main()

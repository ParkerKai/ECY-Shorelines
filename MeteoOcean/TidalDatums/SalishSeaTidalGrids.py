"""Extract Salish Sea great diurnal tide range (GT) and MHHW (NAVD88) at native vyperdatum resolution.

Reads the raw vyperdatum input grids (multi-directory GeoTIFFs
``us_noaa_nos_<DATUM>-NAD83(2011)_2010.0_(nwldatum_4.7.0_20240621).tif``), which
hold one sub-grid per NOAA VDatum region as datum heights above the NAD83(2011)
ellipsoid. For the Salish Sea VDatum regions:

* GT   = MHHW - MLLW (ellipsoid offsets cancel; no geoid needed).
* MHHW = MHHW ellipsoid height converted to NAVD88 with vyper's own PROJ step
         (NAD83(2011) -> NAVD88 via GEOID18), i.e. exactly what vyperdatum does.

Outputs GeoTIFFs (float32, NaN nodata) in OUT_DIR:
* ``SalishSea_<var>_0.001deg.tif`` - WAcoast00 + WAjdfuca14 + WApugets13 mosaic on their
  shared 0.001 deg lattice (the native resolution of these regions).
* ``SalishSea_<var>_WAjdfin00_0.0006deg.tif`` - the finer WAjdfin00 inland grid.

vyper's sub-grids are padded (extrapolated) well beyond each VDatum region, so every
region is clipped to its official VDatum boundary polygon (``<region>.bnd`` from the
local VDatum install), which is where VDatum itself treats the region as valid. Cells
inside a boundary but on land remain; mask land when plotting (SalishSeaTidalMaps.py).

Run from the `vyper` conda environment:
    python SalishSeaTidalGrids.py
"""

import os
from pathlib import Path

VYPER_GRIDS_DIR = Path(r"D:\Data\VLM\vyper_grids")
os.environ["VYPER_GRIDS"] = str(VYPER_GRIDS_DIR)
os.environ["PROJ_DATA"] = str(VYPER_GRIDS_DIR)

import numpy as np
import pyproj
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
pyproj.datadir.set_data_dir(str(VYPER_GRIDS_DIR))
pyproj.network.set_network_enabled(False)

OUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\WLs\SalishSea_TidalDatums"
)
VDATUM_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\tools\vdatum"
)
RELEASE = "nwldatum_4.7.0_20240621"
# NOAA vertical CRS codes for the nwldatum 4.7.0 release (used only for validation).
NOAA_CODES = {"MHHW": 96, "MLLW": 98}
# Output extent (lon_min, lon_max, lat_min, lat_max); snapped to the 0.001 deg lattice.
EXTENT = (-124.95, -122.05, 46.95, 49.40)
MOSAIC_REGIONS = ["WAcoast00_8301", "WAjdfuca14_8301", "WApugets13_8301"]  # later wins
FINE_REGION = "WAjdfin00_8301"
N_CHECK = 5000


def datum_file(datum: str) -> str:
    return str(VYPER_GRIDS_DIR / f"us_noaa_nos_{datum}-NAD83(2011)_2010.0_({RELEASE}).tif")


def read_subgrids(datum: str) -> dict:
    """Return {region: (geotransform, height array [m], NaN nodata)} for the WA regions."""
    path = datum_file(datum)
    out = {}
    for name, _ in gdal.Open(path).GetSubDatasets():
        ds = gdal.Open(name)
        region = (ds.GetMetadataItem("TIFFTAG_DOCUMENTNAME") or "").split("/")[-1]
        if region not in MOSAIC_REGIONS + [FINE_REGION]:
            continue
        band = ds.GetRasterBand(1)
        raw = band.ReadAsArray()
        arr = raw.astype(np.float64) * (band.GetScale() or 1.0) + (band.GetOffset() or 0.0)
        arr[raw == band.GetNoDataValue()] = np.nan
        out[region] = (ds.GetGeoTransform(), arr)
    missing = set(MOSAIC_REGIONS + [FINE_REGION]) - set(out)
    if missing:
        raise RuntimeError(f"{datum}: sub-grids {missing} not found in {path}")
    return out


def read_bnd(region: str) -> list:
    """Parse a VDatum .bnd file into polygon rings; a flag of 1 opens/closes a ring."""
    rings, ring = [], None
    for line in (VDATUM_DIR / region / f"{region}.bnd").read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        lon, lat, flag = float(parts[0]), float(parts[1]), int(parts[2])
        lon = lon - 360 if lon > 180 else lon
        if ring is None:
            ring = [(lon, lat)]
        else:
            ring.append((lon, lat))
            if flag == 1:
                rings.append(ring)
                ring = None
    return rings


def region_mask(region: str, gt, shape) -> np.ndarray:
    """Boolean mask of cells touched by the region's VDatum boundary polygon(s)."""
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(6318)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    vds = gdal.GetDriverByName("MEM").CreateVector("")  # keep a reference: owns the layer
    layer = vds.CreateLayer("bnd", srs)
    for ring_pts in read_bnd(region):
        ring = ogr.Geometry(ogr.wkbLinearRing)
        for lon, lat in ring_pts:
            ring.AddPoint_2D(lon, lat)
        poly = ogr.Geometry(ogr.wkbPolygon)
        poly.AddGeometry(ring)
        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetGeometry(poly)
        layer.CreateFeature(feat)
    ds = gdal.GetDriverByName("MEM").Create("", shape[1], shape[0], 1, gdal.GDT_Byte)
    ds.SetGeoTransform(gt)
    ds.SetProjection(srs.ExportToWkt())
    gdal.RasterizeLayer(ds, [1], layer, burn_values=[1], options=["ALL_TOUCHED=TRUE"])
    return ds.GetRasterBand(1).ReadAsArray().astype(bool)


def mosaic(subgrids: dict, res: float = 0.001):
    """Paste sub-grids (shared lattice of spacing `res`), each clipped to its VDatum boundary."""
    ref_gt = subgrids[MOSAIC_REGIONS[0]][0]
    snap = lambda v, o: o + np.round((v - o) / res) * res  # noqa: E731
    x0, x1 = snap(EXTENT[0], ref_gt[0]), snap(EXTENT[1], ref_gt[0])
    y0, y1 = snap(EXTENT[2], ref_gt[3]), snap(EXTENT[3], ref_gt[3])
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    gt_out = (x0, res, 0.0, y1, 0.0, -res)
    out = np.full((ny, nx), np.nan)
    for region in MOSAIC_REGIONS:
        gt, arr = subgrids[region]
        if not (np.isclose(gt[1], res) and np.isclose(-gt[5], res)):
            raise ValueError(f"{region} resolution {gt[1]} != {res}")
        c0 = int(round((gt[0] - x0) / res))
        r0 = int(round((y1 - gt[3]) / res))
        # Overlap of the sub-grid with the output window.
        rs, cs = max(r0, 0), max(c0, 0)
        re_, ce = min(r0 + arr.shape[0], ny), min(c0 + arr.shape[1], nx)
        if rs >= re_ or cs >= ce:
            continue
        src = arr[rs - r0 : re_ - r0, cs - c0 : ce - c0]
        dst = out[rs:re_, cs:ce]
        inside = region_mask(region, gt_out, out.shape)[rs:re_, cs:ce]
        use = np.isfinite(src) & inside
        dst[use] = src[use]
    return gt_out, out


def cell_centres(gt, shape):
    lon = gt[0] + (np.arange(shape[1]) + 0.5) * gt[1]
    lat = gt[3] + (np.arange(shape[0]) + 0.5) * gt[5]
    return np.meshgrid(lon, lat)


def ellipsoid_to_navd88(gt, h_ell):
    """Convert NAD83(2011) ellipsoid heights to NAVD88 with vyper's GEOID18 step.

    An explicit pipeline (the same step vyper's NOAA -> NAVD88 operations use) avoids
    PROJ silently falling back to a no-op "ballpark" transform outside the operation's
    declared area of use (e.g. offshore of Cape Flattery).
    """
    tf = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +inv +proj=vgridshift +grids=us_noaa_g2018u0.tif +multiplier=1 "
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )
    lon, lat = cell_centres(gt, h_ell.shape)
    ok = np.isfinite(h_ell)
    out = np.full(h_ell.shape, np.nan)
    out[ok] = tf.transform(lon[ok], lat[ok], h_ell[ok])[2]
    out[~np.isfinite(out)] = np.nan
    return out


def validate(gt, rng, mhhw_navd, label: str) -> None:
    """Compare against full vyper datum -> NAVD88 transforms at random cell centres."""
    lon, lat = cell_centres(gt, rng.shape)
    idx = np.flatnonzero(np.isfinite(rng) & np.isfinite(mhhw_navd))
    idx = np.random.default_rng(0).choice(idx, min(N_CHECK, idx.size), replace=False)
    x, y = lon.ravel()[idx], lat.ravel()[idx]
    z = {}
    for datum, code in NOAA_CODES.items():
        tf = pyproj.Transformer.from_crs(
            f"EPSG:6318+NOAA:{code}", "EPSG:6318+EPSG:5703", always_xy=True
        )
        z[datum] = np.asarray(tf.transform(x, y, np.zeros_like(x))[2], dtype=float)
        z[datum][~np.isfinite(z[datum])] = np.nan
    for name, mine, ref in [
        ("GT", rng.ravel()[idx], z["MHHW"] - z["MLLW"]),
        ("MHHW_NAVD88", mhhw_navd.ravel()[idx], z["MHHW"]),
    ]:
        d = np.abs(mine - ref)
        d = d[np.isfinite(d)]
        print(
            f"  {label} {name}: n={d.size} vs vyper transform: median |diff|={np.median(d):.4f} m, "
            f"99th pct={np.percentile(d, 99):.4f} m"
        )


def write_tif(path: Path, gt, arr) -> None:
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(
        str(path), arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32,
        options=["COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"],
    )
    ds.SetGeoTransform(gt)
    ds.SetProjection(pyproj.CRS("EPSG:6318").to_wkt())
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(float("nan"))
    band.WriteArray(arr.astype(np.float32))
    band.SetUnitType("m")
    ds = None
    print(f"  wrote {path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grids = {d: read_subgrids(d) for d in NOAA_CODES}

    products = {}
    # 0.001 deg mosaic (WAcoast00 + WAjdfuca14 + WApugets13).
    gt, mhhw = mosaic(grids["MHHW"])
    _, mllw = mosaic(grids["MLLW"])
    products["0.001deg"] = (gt, mhhw - mllw, ellipsoid_to_navd88(gt, mhhw))
    # Native 0.0006 deg inland grid, clipped to its VDatum boundary.
    gt_f = grids["MHHW"][FINE_REGION][0]
    inside = region_mask(FINE_REGION, gt_f, grids["MHHW"][FINE_REGION][1].shape)
    clip = lambda a: np.where(inside, a, np.nan)  # noqa: E731
    rng_f = clip(grids["MHHW"][FINE_REGION][1] - grids["MLLW"][FINE_REGION][1])
    products["WAjdfin00_0.0006deg"] = (
        gt_f, rng_f, ellipsoid_to_navd88(gt_f, clip(grids["MHHW"][FINE_REGION][1]))
    )

    for tag, (g, rng, mhhw_navd) in products.items():
        print(f"{tag}: {rng.shape[1]}x{rng.shape[0]} cells, GT {np.nanmin(rng):.2f}-{np.nanmax(rng):.2f} m, "
              f"MHHW {np.nanmin(mhhw_navd):.2f}-{np.nanmax(mhhw_navd):.2f} m NAVD88")
        validate(g, rng, mhhw_navd, tag)
        write_tif(OUT_DIR / f"SalishSea_GT_{tag}.tif", g, rng)
        write_tif(OUT_DIR / f"SalishSea_MHHW_NAVD88_{tag}.tif", g, mhhw_navd)


if __name__ == "__main__":
    main()

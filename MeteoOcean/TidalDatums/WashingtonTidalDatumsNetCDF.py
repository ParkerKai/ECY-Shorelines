"""Export all VDatum tidal datums for Washington (plus the Columbia River Datum) to NetCDF.

Washington counterpart of SalishSeaTidalGrids.py. Reads the raw vyperdatum input grids
(multi-directory GeoTIFFs ``us_noaa_nos_<DATUM>-NAD83(2011)_2010.0_(nwldatum_4.7.0_20240621).tif``),
which hold one sub-grid per NOAA VDatum region as datum heights above the NAD83(2011)
ellipsoid, and writes CF-style NetCDF files with, for every datum:

* ``<DATUM>``           - datum height relative to NAVD88 (GEOID18), using vyper's own PROJ
                          step (NAD83(2011) -> NAVD88), i.e. exactly what vyperdatum does.
* ``<DATUM>_ellipsoid`` - datum height above the NAD83(2011) ellipsoid (raw vyper grid).

Tidal datums: MHHW, MHW, MTL, DTL, LMSL, MLW, MLLW. vyper only ships MHHW/MHW/LMSL/MLW/MLLW,
so MTL = (MHW + MLW) / 2 and DTL = (MHHW + MLLW) / 2 (the NOAA/VDatum definitions).
Tidal ranges (ellipsoid offsets cancel): GT = MHHW - MLLW, MN = MHW - MLW.

Outputs in OUT_DIR:
* ``WA_TidalDatums_Mosaic_0.001deg.nc`` - mosaic on the shared 0.001 deg lattice of WAcoast00,
  WAjdfuca14 and WApugets13 (native, exact). WCoffsh00 (0.005 deg offshore) and WAjdfin00
  (0.0006 deg inland) are bilinearly resampled (as PROJ does) and only fill cells not covered
  by a higher-priority region. ``source_region`` records the region used for each cell.
  (WCoffsh00's boundary lies west of -126.2, so it only contributes if EXTENT is widened.)
* ``WA_TidalDatums_<region>_<res>deg.nc`` - one file per VDatum region (WCoffsh00, WAjdfin00,
  WAcoast00, WAjdfuca14, WApugets13) on its native grid, clipped to its boundary; these are
  the inputs to the mosaic.
* ``WA_TidalDatums_Boundaries.gpkg`` - layers ``vdatum_boundary`` (VDatum .bnd polygons) and
  ``grid_extent`` (bounding box of each NetCDF grid) with region metadata attributes.
* ``WA_CRD_ColumbiaRiver_0.0002deg.nc`` - Columbia River Datum on its native grid, plus the
  tidal datums bilinearly resampled onto that grid wherever a VDatum region covers it (vyper
  has no dedicated Columbia estuary tidal grid, so this is limited to WAcoast00's extent).

vyper's sub-grids are padded (extrapolated) well beyond each VDatum region, so every region
is clipped to its official VDatum boundary polygon (``<region>.bnd`` from the local VDatum
install). Cells inside a boundary but on land remain; mask land when plotting.

Run from the `vyper` conda environment (needs netCDF4):
    python WashingtonTidalDatumsNetCDF.py
"""

import os
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

VYPER_GRIDS_DIR = Path(r"D:\Data\VLM\vyper_grids")
os.environ["VYPER_GRIDS"] = str(VYPER_GRIDS_DIR)
os.environ["PROJ_DATA"] = str(VYPER_GRIDS_DIR)

import netCDF4
import numpy as np
import pyproj
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
pyproj.datadir.set_data_dir(str(VYPER_GRIDS_DIR))
pyproj.network.set_network_enabled(False)

OUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\WLs\WA_TidalDatums"
)
VDATUM_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\tools\vdatum"
)
RELEASE = "nwldatum_4.7.0_20240621"
# NOAA vertical CRS codes (height, metres) for the nwldatum 4.7.0 release; used for validation.
NOAA_CODES = {"MHHW": 96, "MHW": 97, "LMSL": 95, "MLW": 99, "MLLW": 98, "CRD": 88}
TIDAL = ["MHHW", "MHW", "LMSL", "MLW", "MLLW"]  # datums read from vyper grids
DERIVED = {"MTL": ("MHW", "MLW"), "DTL": ("MHHW", "MLLW")}  # mean of the two datums
RANGES = {"GT": ("MHHW", "MLLW"), "MN": ("MHW", "MLW")}  # first minus second
LONG_NAMES = {
    "MHHW": "Mean Higher High Water",
    "MHW": "Mean High Water",
    "MTL": "Mean Tide Level",
    "DTL": "Diurnal Tide Level",
    "LMSL": "Local Mean Sea Level",
    "MLW": "Mean Low Water",
    "MLLW": "Mean Lower Low Water",
    "CRD": "Columbia River Datum",
    "GT": "Great diurnal tide range (MHHW - MLLW)",
    "MN": "Mean tide range (MHW - MLW)",
}
# Output extent (lon_min, lon_max, lat_min, lat_max); snapped to the 0.001 deg lattice.
EXTENT = (-124.95, -122.0, 45.5, 49.4)
RES = 0.001

# Mosaic priority, lowest first (later regions overwrite earlier ones where valid).
MOSAIC_REGIONS = [
    "WCoffsh00_8301",
    "WAjdfin00_8301",
    "WAcoast00_8301",
    "WAjdfuca14_8301",
    "WApugets13_8301",
]
LATTICE_REGION = "WAcoast00_8301"  # defines the 0.001 deg lattice
FINE_REGION = "WAjdfin00_8301"
CRD_REGION = "CRD"
N_CHECK = 5000
NC_CHUNK = 512


def datum_file(datum: str) -> str:
    return str(VYPER_GRIDS_DIR / f"us_noaa_nos_{datum}-NAD83(2011)_2010.0_({RELEASE}).tif")


@cache
def subdataset_index(datum: str) -> dict:
    """Map VDatum region name -> GDAL sub-dataset name for a vyper datum file."""
    path = datum_file(datum)
    subs = gdal.Open(path).GetSubDatasets() or [(path, "")]
    index = {}
    for name, _ in subs:
        region = (gdal.Open(name).GetMetadataItem("TIFFTAG_DOCUMENTNAME") or "").split("/")[-1]
        index[region] = name
    return index


def read_region(datum: str, region: str, extent=None):
    """Return (geotransform, height [m], NaN nodata) for one region, optionally windowed.

    `extent` (lon_min, lon_max, lat_min, lat_max) limits the read to that box plus a
    one-cell margin (so bilinear resampling at the box edge still has neighbours).
    """
    index = subdataset_index(datum)
    if region not in index:
        raise RuntimeError(f"{datum}: sub-grid {region} not found in {datum_file(datum)}")
    ds = gdal.Open(index[region])
    gt = ds.GetGeoTransform()
    xoff, yoff, xsize, ysize = 0, 0, ds.RasterXSize, ds.RasterYSize
    if extent is not None:
        x0, x1, y0, y1 = extent
        c0 = max(int(np.floor((x0 - gt[0]) / gt[1])) - 1, 0)
        c1 = min(int(np.ceil((x1 - gt[0]) / gt[1])) + 1, ds.RasterXSize)
        r0 = max(int(np.floor((gt[3] - y1) / -gt[5])) - 1, 0)
        r1 = min(int(np.ceil((gt[3] - y0) / -gt[5])) + 1, ds.RasterYSize)
        if c0 >= c1 or r0 >= r1:
            return None
        xoff, yoff, xsize, ysize = c0, r0, c1 - c0, r1 - r0
    band = ds.GetRasterBand(1)
    raw = band.ReadAsArray(xoff, yoff, xsize, ysize)
    arr = raw.astype(np.float64) * (band.GetScale() or 1.0) + (band.GetOffset() or 0.0)
    arr[raw == band.GetNoDataValue()] = np.nan
    gt = (gt[0] + xoff * gt[1], gt[1], 0.0, gt[3] + yoff * gt[5], 0.0, gt[5])
    return gt, arr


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


def cell_centres_1d(gt, shape):
    lon = gt[0] + (np.arange(shape[1]) + 0.5) * gt[1]
    lat = gt[3] + (np.arange(shape[0]) + 0.5) * gt[5]
    return lon, lat


def target_grid():
    """Geotransform and shape of the 0.001 deg output grid, snapped to the regional lattice."""
    ds = gdal.Open(subdataset_index("MHHW")[LATTICE_REGION])
    ref = ds.GetGeoTransform()
    if not np.isclose(ref[1], RES):
        raise ValueError(f"{LATTICE_REGION} resolution {ref[1]} != {RES}")
    snap = lambda v, o: o + np.round((v - o) / RES) * RES  # noqa: E731
    x0, x1 = snap(EXTENT[0], ref[0]), snap(EXTENT[1], ref[0])
    y0, y1 = snap(EXTENT[2], ref[3]), snap(EXTENT[3], ref[3])
    shape = (int(round((y1 - y0) / RES)), int(round((x1 - x0) / RES)))
    return (x0, RES, 0.0, y1, 0.0, -RES), shape


def resample_to(gt_out, shape, gt_src, src):
    """Place `src` on the output grid; returns (row slice, col slice, values) or None.

    Sources on the same lattice are copied exactly; others are bilinearly interpolated at
    output cell centres (NaN where any neighbour is NaN), matching PROJ's grid interpolation.
    """
    res_x, res_y = gt_out[1], -gt_out[5]
    c_off = (gt_src[0] - gt_out[0]) / res_x
    r_off = (gt_out[3] - gt_src[3]) / res_y
    same_lattice = (
        np.isclose(gt_src[1], res_x) and np.isclose(-gt_src[5], res_y)
        and abs(c_off - round(c_off)) < 1e-3 and abs(r_off - round(r_off)) < 1e-3
    )
    if same_lattice:
        c0, r0 = int(round(c_off)), int(round(r_off))
        rs, cs = max(r0, 0), max(c0, 0)
        re_, ce = min(r0 + src.shape[0], shape[0]), min(c0 + src.shape[1], shape[1])
        if rs >= re_ or cs >= ce:
            return None
        return slice(rs, re_), slice(cs, ce), src[rs - r0 : re_ - r0, cs - c0 : ce - c0]

    lon, lat = cell_centres_1d(gt_out, shape)
    fx = (lon - (gt_src[0] + 0.5 * gt_src[1])) / gt_src[1]
    fy = (lat - (gt_src[3] + 0.5 * gt_src[5])) / gt_src[5]
    cols = np.flatnonzero((fx >= 0) & (fx <= src.shape[1] - 1))
    rows = np.flatnonzero((fy >= 0) & (fy <= src.shape[0] - 1))
    if cols.size == 0 or rows.size == 0:
        return None
    fx, fy = fx[cols], fy[rows]
    i0 = np.minimum(np.floor(fx).astype(int), src.shape[1] - 2)
    j0 = np.minimum(np.floor(fy).astype(int), src.shape[0] - 2)
    dx, dy = (fx - i0)[None, :], (fy - j0)[:, None]
    jj, ii = np.ix_(j0, i0)
    vals = (
        src[jj, ii] * (1 - dx) * (1 - dy)
        + src[jj, ii + 1] * dx * (1 - dy)
        + src[jj + 1, ii] * (1 - dx) * dy
        + src[jj + 1, ii + 1] * dx * dy
    )
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1), vals


def build_mosaic(gt=None, shape=None):
    """Mosaic all tidal datums (ellipsoid heights) on the 0.001 deg grid (or a given grid).

    A cell takes its values from the highest-priority region that is inside its VDatum
    boundary and has every tidal datum defined, so all variables in a cell share a source.
    """
    if gt is None:
        gt, shape = target_grid()
    out = {d: np.full(shape, np.nan, dtype=np.float32) for d in TIDAL}
    source = np.zeros(shape, dtype=np.int8)
    lon, lat = cell_centres_1d(gt, shape)
    box = (lon.min(), lon.max(), lat.min(), lat.max())
    for k, region in enumerate(MOSAIC_REGIONS, start=1):
        placed = {}
        for datum in TIDAL:
            sub = read_region(datum, region, box)
            placed[datum] = None if sub is None else resample_to(gt, shape, *sub)
        if any(p is None for p in placed.values()):
            print(f"  {region}: no overlap with output extent")
            continue
        rs, cs, _ = placed[TIDAL[0]]
        inside = region_mask(region, gt, shape)[rs, cs]
        use = inside & np.all([np.isfinite(placed[d][2]) for d in TIDAL], axis=0)
        for datum in TIDAL:
            out[datum][rs, cs][use] = placed[datum][2][use]
        source[rs, cs][use] = k
        print(f"  {region}: {use.sum():,} cells")
    for k in range(1, len(MOSAIC_REGIONS) + 1):
        print(f"  final cells from {MOSAIC_REGIONS[k - 1]}: {(source == k).sum():,}")
    return gt, out, source


def native_region(region: str, datums: list):
    """Read datums on a region's native grid, clip to its VDatum boundary, crop to data."""
    grids = {d: read_region(d, region) for d in datums}
    gt = grids[datums[0]][0]
    arrs = {d: g[1] for d, g in grids.items()}
    inside = region_mask(region, gt, arrs[datums[0]].shape)
    valid = inside & np.all([np.isfinite(a) for a in arrs.values()], axis=0)
    rows, cols = np.flatnonzero(valid.any(axis=1)), np.flatnonzero(valid.any(axis=0))
    rsl, csl = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
    arrs = {d: np.where(valid, a, np.nan)[rsl, csl] for d, a in arrs.items()}
    gt = (gt[0] + csl.start * gt[1], gt[1], 0.0, gt[3] + rsl.start * gt[5], 0.0, gt[5])
    return gt, arrs


def geoid_offset(gt, valid: np.ndarray) -> np.ndarray:
    """Return the additive NAD83(2011) ellipsoid -> NAVD88 offset (-N, GEOID18) per cell.

    Uses vyper's GEOID18 vgridshift step as an explicit pipeline, which avoids PROJ silently
    falling back to a no-op "ballpark" transform outside the operation's area of use. The
    step is a pure vertical shift, so it is evaluated once at h=0 and applied to every datum.
    """
    tf = pyproj.Transformer.from_pipeline(
        "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad "
        "+step +inv +proj=vgridshift +grids=us_noaa_g2018u0.tif +multiplier=1 "
        "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )
    lon, lat = np.meshgrid(*cell_centres_1d(gt, valid.shape))
    out = np.full(valid.shape, np.nan)
    z = np.asarray(tf.transform(lon[valid], lat[valid], np.zeros(valid.sum()))[2], dtype=float)
    z[~np.isfinite(z) | (np.abs(z) > 1e3)] = np.nan
    out[valid] = z
    return out


def build_variables(gt, ell: dict) -> dict:
    """Return {name: array} of NAVD88 heights, ellipsoid heights and tidal ranges."""
    ell = dict(ell)
    for name, (a, b) in DERIVED.items():
        if a in ell and b in ell:
            ell[name] = 0.5 * (ell[a] + ell[b])
    valid = np.any([np.isfinite(a) for a in ell.values()], axis=0)
    offset = geoid_offset(gt, valid)
    order = [d for d in ["MHHW", "MHW", "MTL", "DTL", "LMSL", "MLW", "MLLW", "CRD"] if d in ell]
    variables = {d: ell[d] + offset for d in order}
    for name, (a, b) in RANGES.items():
        if a in ell and b in ell:
            variables[name] = ell[a] - ell[b]
    variables.update({f"{d}_ellipsoid": ell[d] for d in order})
    return variables


def validate(gt, variables: dict, label: str) -> None:
    """Compare NAVD88 datums with full vyper datum -> NAVD88 transforms at random cells."""
    datums = [d for d in NOAA_CODES if d in variables]
    lon, lat = np.meshgrid(*cell_centres_1d(gt, variables[datums[0]].shape))
    ok = np.all([np.isfinite(variables[d]) for d in datums], axis=0)
    idx = np.flatnonzero(ok)
    idx = np.random.default_rng(0).choice(idx, min(N_CHECK, idx.size), replace=False)
    x, y = lon.ravel()[idx], lat.ravel()[idx]
    for datum in datums:
        tf = pyproj.Transformer.from_crs(
            f"EPSG:6318+NOAA:{NOAA_CODES[datum]}", "EPSG:6318+EPSG:5703", always_xy=True
        )
        ref = np.asarray(tf.transform(x, y, np.zeros_like(x))[2], dtype=float)
        d = np.abs(variables[datum].ravel()[idx] - ref)
        d = d[np.isfinite(d)]
        print(
            f"  {label} {datum}: n={d.size} vs vyper transform: median |diff|={np.median(d):.4f} m, "
            f"99th pct={np.percentile(d, 99):.4f} m"
        )


@cache
def vyper_meta(datum: str, region: str) -> dict:
    """GeoTIFF metadata of one vyper sub-grid (TIFF tags plus GDAL metadata items)."""
    ds = gdal.Open(subdataset_index(datum)[region])
    meta = dict(ds.GetMetadata())
    doc = meta.get("TIFFTAG_DOCUMENTNAME", "").split("/")
    meta["vdatum_version"] = doc[-2].split(":")[-1] if len(doc) > 1 else ""
    meta["band_description"] = ds.GetRasterBand(1).GetDescription()
    return meta


def source_attrs(datum: str, regions: list) -> dict:
    """Variable attributes describing the vyper grid(s) a datum was read from."""
    metas = {r: vyper_meta(datum, r) for r in regions}
    keys = {
        "vdatum_version": "vdatum_version",
        "hydroid_height_uncertainty": "hydroid_height_uncertainty",
        "TIFFTAG_DATETIME": "source_grid_datetime",
        "TIFFTAG_COPYRIGHT": "copyright",
        "area_of_use": "area_of_use",
        "terms_of_use_agreement_uri": "terms_of_use_agreement_uri",
        "target_crs_epsg_code": "target_crs_epsg_code",
        "TIFFTAG_IMAGEDESCRIPTION": "vyper_pipeline",
    }
    attrs = {
        "vyper_grid_file": Path(datum_file(datum)).name,
        "vdatum_regions": " ".join(regions),
    }
    for key, out in keys.items():
        vals = {r: m[key] for r, m in metas.items() if m.get(key)}
        if not vals:
            continue
        attrs[out] = (
            next(iter(vals.values())) if len(vals) == 1 or len(set(vals.values())) == 1
            else "; ".join(f"{r}: {v}" for r, v in vals.items())
        )
    return attrs


def region_info(region: str) -> dict:
    """Parse the VDatum region .met (or CRD .inf) file into {key: value}; lon to -180..180."""
    folder = VDATUM_DIR / region
    path = next((p for p in (folder / f"{region}.met", folder / f"{region}.inf") if p.exists()), None)
    info = {}
    if path is None:
        return info
    for line in path.read_text().splitlines():
        if line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.endswith(("minlon", "maxlon")) and float(val) > 180:
            val = f"{float(val) - 360:.10f}"
        if key.startswith("crd_ascii_orig") or key == "grids":
            continue
        info[key] = val.strip()
    return info


def global_region_attrs(regions: list) -> dict:
    """Global attributes carrying the VDatum region metadata (prefixed when several regions)."""
    attrs = {"vdatum_regions": " ".join(regions), "nwldatum_release": RELEASE}
    for region in regions:
        pre = f"{region}__" if len(regions) > 1 else ""
        for key, val in region_info(region).items():
            attrs[f"{pre}vdatum_{key.replace('.', '_')}"] = val
        meta = vyper_meta("CRD" if region == CRD_REGION else "MHHW", region)
        attrs[f"{pre}vdatum_version"] = meta["vdatum_version"]
        attrs[f"{pre}vdatum_boundary_file"] = f"{region}.bnd"
    return attrs



def var_attrs(name: str, datum_regions: dict | None = None) -> dict:
    datum_regions = datum_regions or {}
    if name.endswith("_ellipsoid"):
        datum = name.removesuffix("_ellipsoid")
        attrs = {
            "long_name": f"{LONG_NAMES[datum]} ({datum}) height above NAD83(2011) ellipsoid",
            "standard_name": "height_above_reference_ellipsoid",
            "units": "m",
            "vertical_datum": "NAD83(2011) ellipsoid (EPSG:6318)",
        }
    elif name in RANGES:
        a, b = RANGES[name]
        return {"long_name": LONG_NAMES[name], "units": "m", "derived_from": f"{a} - {b}"}
    else:
        datum = name
        attrs = {
            "long_name": f"{LONG_NAMES[name]} ({name}) height relative to NAVD88",
            "units": "m",
            "vertical_datum": "NAVD88 (EPSG:5703) via GEOID18",
            "positive": "up",
        }
    if datum in DERIVED:
        a, b = DERIVED[datum]
        attrs["derived_from"] = f"({a} + {b}) / 2"
        attrs["vdatum_regions"] = " ".join(datum_regions.get(a, []))
    elif datum in datum_regions:
        attrs |= source_attrs(datum, datum_regions[datum])
    return attrs


def write_nc(
    path: Path, gt, variables: dict, source=None, title: str = "",
    attrs: dict | None = None, datum_regions: dict | None = None,
) -> None:
    """Write a CF-1.8 NetCDF4 file; latitude is stored ascending."""
    lon, lat = cell_centres_1d(gt, next(iter(variables.values())).shape)
    tmp = path.with_suffix(".nc.tmp")
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as nc:
        nc.Conventions = "CF-1.8"
        nc.title = title
        nc.institution = "Washington State Department of Ecology"
        nc.source = (
            f"vyperdatum NOAA VDatum grids ({RELEASE}) us_noaa_nos_<DATUM>-NAD83(2011) GeoTIFFs; "
            "NAVD88 via GEOID18 (us_noaa_g2018u0.tif); regions clipped to VDatum .bnd polygons"
        )
        nc.comment = (
            "MTL=(MHW+MLW)/2, DTL=(MHHW+MLLW)/2. Values are not masked to water; "
            "cells inside a VDatum boundary but on land remain."
        )
        nc.history = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} created by {Path(__file__).name}"
        nc.setncatts(attrs or {})
        nc.geospatial_lon_min, nc.geospatial_lon_max = float(lon.min()), float(lon.max())
        nc.geospatial_lat_min, nc.geospatial_lat_max = float(lat.min()), float(lat.max())
        nc.geospatial_lon_resolution = abs(gt[1])
        nc.geospatial_lat_resolution = abs(gt[5])

        nc.createDimension("lat", lat.size)
        nc.createDimension("lon", lon.size)
        v = nc.createVariable("lat", "f8", ("lat",))
        v[:] = lat[::-1]
        v.setncatts({"standard_name": "latitude", "units": "degrees_north", "axis": "Y"})
        v = nc.createVariable("lon", "f8", ("lon",))
        v[:] = lon
        v.setncatts({"standard_name": "longitude", "units": "degrees_east", "axis": "X"})

        crs = nc.createVariable("crs", "i4")
        crs.grid_mapping_name = "latitude_longitude"
        crs.crs_wkt = pyproj.CRS("EPSG:6318").to_wkt()
        crs.epsg_code = "EPSG:6318"
        crs.semi_major_axis = 6378137.0
        crs.inverse_flattening = 298.257222101

        chunks = (min(NC_CHUNK, lat.size), min(NC_CHUNK, lon.size))
        for name, arr in variables.items():
            v = nc.createVariable(
                name, "f4", ("lat", "lon"), zlib=True, complevel=4, shuffle=True,
                chunksizes=chunks, fill_value=np.float32(np.nan),
            )
            v.setncatts(var_attrs(name, datum_regions) | {"grid_mapping": "crs"})
            v[:] = arr[::-1].astype(np.float32)
        if source is not None:
            v = nc.createVariable(
                "source_region", "i1", ("lat", "lon"), zlib=True, complevel=4,
                chunksizes=chunks, fill_value=np.int8(0),
            )
            v.long_name = "VDatum region supplying the values in each cell"
            v.flag_values = np.arange(1, len(MOSAIC_REGIONS) + 1, dtype=np.int8)
            v.flag_meanings = " ".join(MOSAIC_REGIONS)
            v.grid_mapping = "crs"
            v[:] = source[::-1]
    tmp.replace(path)
    print(f"  wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def summarise(tag: str, gt, variables: dict) -> None:
    shape = next(iter(variables.values())).shape
    print(f"{tag}: {shape[1]}x{shape[0]} cells, res {gt[1]:.6f} deg")
    for name, arr in variables.items():
        if not name.endswith("_ellipsoid"):
            print(f"  {name:5s} {np.nanmin(arr):7.3f} to {np.nanmax(arr):7.3f} m")

def used_regions(source: np.ndarray) -> list:
    return [r for k, r in enumerate(MOSAIC_REGIONS, start=1) if (source == k).any()]


def export_grid(path: Path, gt, ell: dict, label: str, title: str, regions: list,
                datum_regions: dict, source=None) -> dict:
    variables = build_variables(gt, ell)
    summarise(label, gt, variables)
    validate(gt, variables, label)
    shape = next(iter(variables.values())).shape
    write_nc(path, gt, variables, source, title, global_region_attrs(regions), datum_regions)
    return {"file": path.name, "gt": gt, "shape": shape, "regions": regions}


def write_geopackage(path: Path, records: list) -> None:
    """GeoPackage with the VDatum boundary polygons and the grid extent of every NetCDF file."""
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(6318)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    path.unlink(missing_ok=True)
    ds = gdal.GetDriverByName("GPKG").Create(str(path), 0, 0, 0, gdal.GDT_Unknown)
    fields = [
        ("name", ogr.OFTString), ("netcdf_file", ogr.OFTString), ("vdatum_regions", ogr.OFTString),
        ("vdatum_version", ogr.OFTString), ("resolution_deg", ogr.OFTReal),
        ("ncols", ogr.OFTInteger), ("nrows", ogr.OFTInteger), ("tidal_epoch", ogr.OFTString),
        ("tidal_released_date", ogr.OFTString), ("bnd_released_date", ogr.OFTString),
        ("horizontal_datum", ogr.OFTString),
    ]
    layers = {}
    for lname, gtype in (("vdatum_boundary", ogr.wkbMultiPolygon), ("grid_extent", ogr.wkbPolygon)):
        layers[lname] = ds.CreateLayer(lname, srs, gtype)
        for fname, ftype in fields:
            layers[lname].CreateField(ogr.FieldDefn(fname, ftype))
    for rec in records:
        gt, (nrow, ncol) = rec["gt"], rec["shape"]
        main = rec["regions"][0]
        info = region_info(main)
        meta = vyper_meta("CRD" if main == CRD_REGION else "MHHW", main)
        values = {
            "name": rec["file"].removesuffix(".nc"), "netcdf_file": rec["file"],
            "vdatum_regions": " ".join(rec["regions"]), "vdatum_version": meta["vdatum_version"],
            "resolution_deg": abs(gt[1]), "ncols": ncol, "nrows": nrow,
            "tidal_epoch": info.get("tidal_epoch"),
            "tidal_released_date": info.get("tidal.released_date") or info.get("released_date"),
            "bnd_released_date": info.get("bnd.released_date"), "horizontal_datum": info.get("horz"),
        }
        geoms = {}
        if rec.get("boundary"):
            mp = ogr.Geometry(ogr.wkbMultiPolygon)
            for ring_pts in read_bnd(rec["boundary"]):
                ring = ogr.Geometry(ogr.wkbLinearRing)
                for lon, lat in ring_pts:
                    ring.AddPoint_2D(lon, lat)
                ring.CloseRings()
                poly = ogr.Geometry(ogr.wkbPolygon)
                poly.AddGeometry(ring)
                mp.AddGeometry(poly)
            geoms["vdatum_boundary"] = mp
        x0, y1 = gt[0], gt[3]
        x1, y0 = x0 + ncol * gt[1], y1 + nrow * gt[5]
        box = ogr.CreateGeometryFromWkt(
            f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"
        )
        geoms["grid_extent"] = box
        for lname, geom in geoms.items():
            feat = ogr.Feature(layers[lname].GetLayerDefn())
            for k, val in values.items():
                if val is not None:
                    feat.SetField(k, val)
            feat.SetGeometry(geom)
            layers[lname].CreateFeature(feat)
    ds = None
    print(f"  wrote {path}")


##################### MAin #######################
OUT_DIR.mkdir(parents=True, exist_ok=True)
records = []

print("Mosaic 0.001 deg:")
gt, ell, source = build_mosaic()
used = used_regions(source)
rec = export_grid(
    OUT_DIR / "WA_TidalDatums_Mosiac_0.001deg.nc", gt, ell, "0.001deg",
    "Washington VDatum tidal datums (0.001 deg mosaic)", used,
    {d: used for d in TIDAL}, source,
)
records.append(rec)  # extent only: the per-region boundaries are in the regional records
del ell, source

# One NetCDF per VDatum region on its native grid (the inputs to the mosaic).
for region in MOSAIC_REGIONS:
    print(f"Native {region}:")
    gt, ell = native_region(region, TIDAL)
    short = region.removesuffix("_8301")
    rec = export_grid(
        OUT_DIR / f"WA_TidalDatums_{short}_{gt[1]:.4g}deg.nc", gt, ell, short,
        f"Washington VDatum tidal datums ({region} native {gt[1]:.4g} deg grid)",
        [region], {d: [region] for d in TIDAL},
    )
    rec["boundary"] = region
    records.append(rec)
    del ell

print("Native CRD:")
gt, ell = native_region(CRD_REGION, ["CRD"])
# Add the tidal datums on the CRD grid (resampled from the VDatum regions covering the river).
print("  tidal datums on CRD grid:")
_, tidal_ell, crd_source = build_mosaic(gt, ell["CRD"].shape)
ell.update(tidal_ell)
del tidal_ell
used = used_regions(crd_source)
rec = export_grid(
    OUT_DIR / "WA_CRD_ColumbiaRiver_0.0002deg.nc", gt, ell, "CRD",
    "Columbia River Datum (VDatum CRD native grid) with tidal datums resampled onto it",
    [CRD_REGION, *used], {"CRD": [CRD_REGION]} | {d: used for d in TIDAL}, crd_source,
)
rec["boundary"] = CRD_REGION
records.append(rec)

print("GeoPackage:")
write_geopackage(OUT_DIR / "WA_TidalDatums_Boundaries.gpkg", records)

"""Compute tidal datums at every CoSMoS water-level station using NOAA's tadc.

For each county netcdf in WaterLevels_Combined_000, the hourly `waterlevel`
(NAVD88, UTC) of every station is clipped to the NOAA 19-year epoch and passed
to tadc (First Reduction method, no control station). One parquet file per
county is written to OUT_DIR with one row per station.

Run from the `coastal` conda environment:
    python CosmosTidalDatums.py [county ...]
"""

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Without the conda env's DLL dirs on PATH (non-activated shell), MKL crashes
# numpy.linalg.lstsq (used by tadc's polynomial peak fit) with 0xC06D007F.
_prefix = Path(sys.prefix)
os.environ["PATH"] = os.pathsep.join(
    [str(_prefix), str(_prefix / "Library" / "bin"), os.environ.get("PATH", "")]
)

import numpy as np
import pandas as pd
import xarray as xr

WL_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\WLs\WaterLevels\WaterLevels_Combined_000"
)
OUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\WLs\Cosmos_TidalDatums"
)
FILE_PATTERN = "Reanalysis_and_Projected_CoSMoSwaterlevels_{county}.nc"

COUNTIES = [
    "clallam", "island", "jefferson", "king", "kitsap", "mason", "pierce",
    "sanjuan", "skagit", "snohomish", "thurston", "whatcom", "OutOfCounty",
]

EPOCH_START, EPOCH_END = "1983-01-01", "2001-12-31 23:59:59"  # NOAA NTDE 1983-2001
VARIABLE = "waterlevel"
MIN_VALID_FRACTION = 0.8
N_WORKERS = 6
# Any run of this many identical consecutive values is treated as a flatline
# (e.g. a shallow cell going dry); the station's datums are then left NaN.
MAX_FLAT_RUN = 3


def has_flatline(vals: np.ndarray, run: int = MAX_FLAT_RUN) -> bool:
    v = vals[np.isfinite(vals)]
    if len(v) < run:
        return False
    same = np.r_[False, v[1:] == v[:-1]].astype(int)
    # a run of `run` identical values = run-1 consecutive "same" flags
    counts = np.convolve(same, np.ones(run - 1, dtype=int), mode="valid")
    return bool((counts == run - 1).any())

DATUM_KEYS = ["HWL", "MHHW", "MHW", "DTL", "MTL", "MSL", "MLW", "MLLW", "DHQ", "DLQ", "MN", "GT", "LWL"]


def station_datums(args: tuple) -> dict:
    """Run tadc on one station time series; returns a flat dict (NaN datums on failure)."""
    name, lon, lat, times, vals = args
    import tadc  # imported here so worker processes load it themselves

    row = {"station": name, "lon": lon, "lat": lat, "n_valid": int(np.isfinite(vals).sum()), "status": "ok"}
    row.update({k: np.nan for k in DATUM_KEYS})
    if row["n_valid"] < MIN_VALID_FRACTION * len(vals):
        row["status"] = "insufficient_data"
        return row
    if has_flatline(vals):
        row["status"] = "flatlined"
        return row
    try:
        df = pd.DataFrame({"time": times, "val": vals})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = tadc.run(
                data=df,
                Time_Zone="GMT",
                Units="Meters",
                Subordinate_Lat=lat,
                Subordinate_Lon=lon,
                make_plots=False,
            )
        for k in DATUM_KEYS:
            row[k] = float(out.datums[k])
    except Exception as exc:  # keep going; record the failure
        row["status"] = f"error: {exc}"[:200]
    return row


def process_county(county: str) -> Path | None:
    nc = WL_DIR / FILE_PATTERN.format(county=county)
    if not nc.exists():
        print(f"{county}: missing {nc}")
        return None
    print(f"{county}: loading {nc.name}")
    ds = xr.open_dataset(nc)
    ds = ds.sel(time=slice(EPOCH_START, EPOCH_END))
    wl = ds[VARIABLE].load()
    stations = [str(s) for s in wl["station"].values]
    lons, lats = ds["lon"].load().values, ds["lat"].load().values
    times = pd.DatetimeIndex(wl["time"].values)
    jobs = [(s, float(lons[i]), float(lats[i]), times, wl.values[:, i]) for i, s in enumerate(stations)]
    ds.close()

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        rows = list(ex.map(station_datums, jobs, chunksize=4))

    out = pd.DataFrame(rows)
    out.insert(0, "county", county)
    out["epoch"] = f"{EPOCH_START[:4]}-{EPOCH_END[:4]}"
    out["vertical_datum"] = "NAVD88"
    out["units"] = "m"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"CosmosTidalDatums_{county}.parquet"
    out.to_parquet(path, index=False)
    n_ok = (out["status"] == "ok").sum()
    print(f"{county}: {n_ok}/{len(out)} stations OK -> {path}")
    return path


def main() -> None:
    counties = sys.argv[1:] or COUNTIES
    for county in counties:
        process_county(county)


if __name__ == "__main__":
    main()

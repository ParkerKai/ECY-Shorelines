"""
Download and cache NOAA STOFS forecasts (SSCOFS and STOFS3D) for a tide gauge location.

Usage:
    from STOFS_downloader import download_stofs_forecasts
    
    result = download_stofs_forecasts(
        gauge_id="9449424",
        lat=48.317,
        lon=-123.133,
        output_dir=Path(...),
        download_sscofs=True,
        download_stofs3d=True,
        verify_ssl=False
    )
    
    # result contains paths to downloaded NetCDF files and metadata
"""

import sys
import logging
from datetime import datetime
from pathlib import Path

sys.path.insert(0, r"C:\Users\kaip461\GitHub\Kai_Python\DataDownload\NOAA_Forecast")

from Download_SSCOFS import download_sscofs_point
from Download_STOFS3D_Pac import download_stofs3d_pac_point


def download_stofs_forecasts(
    gauge_id: str,
    lat: float,
    lon: float,
    output_dir: Path | None = None,
    download_sscofs: bool = True,
    download_stofs3d: bool = True,
    source: str = "station",
    verify_ssl: bool = False,
) -> dict:
    """
    Download NOAA STOFS forecasts for a tide gauge location.
    
    Parameters
    ----------
    gauge_id : str
        NOAA tide gauge ID (e.g., "9449424" for Cherry Point).
    lat : float
        Latitude of the gauge (or location of interest).
    lon : float
        Longitude of the gauge (or location of interest).
    output_dir : Path, optional
        Root directory for forecast data. Defaults to D:\\Data\\WL_Forecast.
    download_sscofs : bool
        Whether to download SSCOFS (Strait of San Juan de Fuca) forecast.
    download_stofs3d : bool
        Whether to download STOFS-3D-Pacific forecast.
    source : str
        "station" (small, recommended) or "mesh" (nearest node, large reads).
    verify_ssl : bool
        Whether to verify SSL certificates (False for firewall testing).
    
    Returns
    -------
    dict
        Dictionary with keys "sscofs" and "stofs3d", each containing:
            - "cycle_file": Path to per-cycle NetCDF
            - "combined_file": Path to merged historical NetCDF
            - "cycle": datetime of the forecast cycle
            - "point": dict with model point metadata
        Missing datasets have None values.
    """
    if output_dir is None:
        from forecast_utils import DEFAULT_OUTPUT_ROOT
        output_dir = DEFAULT_OUTPUT_ROOT
    
    output_dir = Path(output_dir)
    location_name = f"TideGauge_{gauge_id}"
    
    result = {"sscofs": None, "stofs3d": None, "gauge_id": gauge_id, "timestamp": datetime.utcnow()}
    
    try:
        if download_sscofs:
            logging.info(f"Downloading SSCOFS forecast for gauge {gauge_id}...")
            sscofs_result = download_sscofs_point(
                lat, lon,
                name=location_name,
                source=source,
                output_root=output_dir,
                overwrite=False,
                verify_ssl=verify_ssl
            )
            result["sscofs"] = sscofs_result
            logging.info(f"✓ SSCOFS downloaded to {sscofs_result['combined_file']}")
    except Exception as e:
        logging.error(f"Failed to download SSCOFS: {e}")
        result["sscofs"] = None
    
    try:
        if download_stofs3d:
            logging.info(f"Downloading STOFS-3D-Pacific forecast for gauge {gauge_id}...")
            stofs3d_result = download_stofs3d_pac_point(
                lat, lon,
                name=location_name,
                source=source,
                output_root=output_dir,
                overwrite=False,
                verify_ssl=verify_ssl
            )
            result["stofs3d"] = stofs3d_result
            logging.info(f"✓ STOFS-3D-Pac downloaded to {stofs3d_result['combined_file']}")
    except Exception as e:
        logging.error(f"Failed to download STOFS-3D-Pacific: {e}")
        result["stofs3d"] = None
    
    return result


PETSS_BASE_URL = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/petss/prod"
PETSS_MASTER_URL = "https://slosh.nws.noaa.gov/petss/datafiles/master.csv"
FT_TO_M = 0.3048
PETSS_MISSING = 9999.0


def _petss_find_latest_cycle(verify_ssl: bool, tarball: str, max_back_days: int = 3):
    """Return (cycle_datetime, url) of the newest cycle whose tarball is available."""
    import requests
    from datetime import timedelta, timezone

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    for back_h in range(0, max_back_days * 24 + 1):
        t = now - timedelta(hours=back_h)
        if t.hour % 6 != 0:
            continue
        url = f"{PETSS_BASE_URL}/petss.{t:%Y%m%d}/petss.t{t:%H}z.{tarball}"
        try:
            if requests.head(url, timeout=30, verify=verify_ssl, allow_redirects=True).status_code == 200:
                return t, url
        except requests.RequestException:
            continue
    raise RuntimeError("No available P-ETSS cycle found on NOMADS")


def download_petss_forecast(
    gauge_id: str,
    output_dir: Path | None = None,
    ensemble: str = "naefs",
    cycle: datetime | None = None,
    verify_ssl: bool = False,
    overwrite: bool = False,
) -> dict:
    """
    Download the NOAA P-ETSS (Probabilistic Extra-Tropical Storm Surge) forecast for a tide gauge.

    P-ETSS provides, for each NOAA tide gauge, tide, surge, total water level (TWL) and the
    10th/90th percentile ensemble surge/TWL out to ~4.25 days. Data come from the operational
    NOMADS per-cycle CSV tarball (cycles 00/06/12 UTC); only the requested station CSV is kept.

    Datum/units: the files are in FEET relative to MLLW (verified: tide range ~ -3.5 to +10.8 ft
    at Cherry Point against MHHW=9.15 ft, HAT=10.96 ft, MLLW=0 in the P-ETSS master station
    table). Output columns are converted to METERS above MLLW.

    Parameters
    ----------
    gauge_id : str
        NOAA station ID (e.g., "9449424").
    output_dir : Path, optional
        Root directory; files go in <output_dir>/PETSS/<gauge_id>/.
    ensemble : str
        "naefs" (GEFS+CMC ensemble, default; matches the P-ETSS NAEFS web page) or "gefs".
    cycle : datetime, optional
        Specific cycle (UTC, 00/06/12). Defaults to the latest available.
    verify_ssl : bool
        Whether to verify SSL certificates.
    overwrite : bool
        Re-download even if the cycle file exists.

    Returns
    -------
    dict
        "data": DataFrame (UTC time index) with columns tide_m, obs_m, surge_m, bias_m, twl_m,
        surge_p90_m, twl_p90_m, surge_p10_m, twl_p10_m (obs/surge/bias/twl* are NaN where missing;
        surge/twl exist only for the forecast period at hourly steps, tide every 6 min),
        "csv_file", "cycle", "datum" ("MLLW"), "units" ("m"), "station" (master table row).
    """
    import io
    import tarfile
    import numpy as np
    import pandas as pd
    import requests

    if ensemble not in ("naefs", "gefs"):
        raise ValueError("ensemble must be 'naefs' or 'gefs'")
    tarball = "csv.tar.gz" if ensemble == "naefs" else "gefs_csv.tar.gz"

    if output_dir is None:
        from forecast_utils import DEFAULT_OUTPUT_ROOT
        output_dir = DEFAULT_OUTPUT_ROOT
    out = Path(output_dir) / "PETSS" / str(gauge_id)
    out.mkdir(parents=True, exist_ok=True)

    if cycle is None:
        cycle, url = _petss_find_latest_cycle(verify_ssl, tarball)
    else:
        url = f"{PETSS_BASE_URL}/petss.{cycle:%Y%m%d}/petss.t{cycle:%H}z.{tarball}"

    csv_file = out / f"petss_{ensemble}_{cycle:%Y%m%d_%H}z_{gauge_id}.csv"
    if overwrite or not csv_file.exists():
        logging.info(f"Downloading P-ETSS {ensemble} cycle {cycle:%Y-%m-%d %Hz} from {url}")
        resp = requests.get(url, timeout=600, verify=verify_ssl)
        resp.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tar:
            member = next((m for m in tar.getmembers() if Path(m.name).name == f"{gauge_id}.csv"), None)
            if member is None:
                raise ValueError(f"Station {gauge_id} not found in P-ETSS cycle {cycle:%Y%m%d %Hz}")
            csv_file.write_bytes(tar.extractfile(member).read())

    df = pd.read_csv(csv_file, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df["TIME"] = pd.to_datetime(df["TIME"].astype(str), format="%Y%m%d%H%M")
    df = df.set_index("TIME").rename_axis("time")
    df = df.replace(PETSS_MISSING, np.nan) * FT_TO_M
    df = df.rename(columns={
        "TIDE": "tide_m", "OB": "obs_m", "SURGE": "surge_m", "BIAS": "bias_m", "TWL": "twl_m",
        "SURGE90p": "surge_p90_m", "TWL90p": "twl_p90_m",
        "SURGE10p": "surge_p10_m", "TWL10p": "twl_p10_m",
    })

    # Datum check against the P-ETSS station table (MLLW column should be 0 and tide within HAT/LAT)
    station = None
    try:
        master = pd.read_csv(io.StringIO(requests.get(PETSS_MASTER_URL, timeout=60, verify=verify_ssl).text))
        row = master[master["Station ID"].astype(str) == str(gauge_id)]
        if len(row):
            station = row.iloc[0].to_dict()
            hat_m = station["HAT"] * FT_TO_M
            if df["tide_m"].max() > hat_m + 0.3 or station["MLLW"] != 0:
                logging.warning("P-ETSS tide exceeds HAT or MLLW != 0; verify datum for this station")
    except Exception as e:
        logging.warning(f"Could not verify P-ETSS datum from master table: {e}")

    return {
        "data": df, "csv_file": csv_file, "cycle": cycle, "datum": "MLLW",
        "units": "m", "ensemble": ensemble, "station": station, "gauge_id": gauge_id,
    }


def estimate_model_offset_m(forecast_file: Path, observed_m, max_hours: int = 24 * 30) -> dict:
    """
    Empirical mean offset (model - gauge observation, metres) over the model/observation overlap.

    Use to check the vertical reference of a STOFS series against the gauge: an offset near 0
    means the model is in the gauge datum. Includes any mean surge/model bias in the window.

    Parameters
    ----------
    forecast_file : Path
        Combined NetCDF with water_level (m) and time.
    observed_m : pd.Series
        Gauge observations in metres, in the gauge datum (UTC index).
    """
    import pandas as pd
    import xarray as xr

    with xr.open_dataset(forecast_file) as ds:
        model = pd.Series(ds["water_level"].values, index=pd.to_datetime(ds["time"].values))
    model.index = model.index.round("h")
    model = model.groupby(level=0).mean()
    obs = observed_m.dropna()
    obs = obs.loc[obs.index.max() - pd.Timedelta(hours=max_hours):]
    both = pd.concat([model, obs], axis=1, keys=["model", "obs"]).dropna()
    if len(both) < 24:
        return {"offset_m": float("nan"), "n": len(both), "corr": float("nan")}
    diff = both["model"] - both["obs"]
    return {"offset_m": float(diff.mean()), "n": len(both), "std_m": float(diff.std()),
            "corr": float(both.corr().iloc[0, 1])}


def load_stofs_forecast(forecast_file: Path):
    """
    Load STOFS forecast data from NetCDF file.
    
    Parameters
    ----------
    forecast_file : Path
        Path to combined NetCDF forecast file.
    
    Returns
    -------
    xarray.Dataset
        Dataset with water_level and is_forecast variables.
    """
    import xarray as xr
    return xr.open_dataset(forecast_file)

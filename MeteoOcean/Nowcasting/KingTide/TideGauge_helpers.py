"""
Tide gauge helpers: loading the hourly archive (observations, predictions, NTR)
and supplementing it with preliminary 6-min water levels and 6-min tide
predictions (through the end of the coming March), using the download helpers
in Kai_Python/DataDownload/TideGauge.

Raw downloads are cached per gauge in TEMP_DIR; the archive itself is not
modified. Only data newer than the archive's last observation is added.
"""

import sys
import json
import logging
import warnings
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, r"C:\Users\kaip461\GitHub\Kai_Python\DataDownload\TideGauge")
from utils_download_coops import (  # noqa: E402
    COOPSRequest,
    fetch_observed_water_levels,
    fetch_tide_predictions,
)

# Tide gauge archive location (hourly)
TIDE_GAUGE_ARCHIVE = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data\TideGauge\Hourly"
)

TEMP_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\temp_TGdata"
)
OBS_PRODUCT = "water_level"  # preliminary 6-min observations
PRED_INTERVAL = "6"  # 6-min predictions
M_TO_FT = 1 / 0.3048  # archive and COOPS downloads are metric; all analysis is in feet


def load_gauge_datum(gauge_id: str) -> str:
    """Read the vertical datum from the metadata_*_<id>.json sidecar ('' if unavailable)."""
    folder = TIDE_GAUGE_ARCHIVE / f"NOAA_TG_{gauge_id}"
    for f in folder.glob(f"metadata_*_{gauge_id}.json"):
        with open(f) as fh:
            return str(json.load(fh).get("Datum", ""))
    return ""


def load_gauge_datums(gauge_id: str) -> dict:
    """Read the datums_*_<id>.json sidecar ({} if unavailable); values are metres."""
    folder = TIDE_GAUGE_ARCHIVE / f"NOAA_TG_{gauge_id}"
    for f in folder.glob(f"datums_*_{gauge_id}.json"):
        with open(f) as fh:
            return json.load(fh)
    return {}


def load_gauge_vdatums(gauge_id: str) -> dict:
    """Read the Vdatum_datums_*_<id>.json sidecar (VDatum-derived datums, {} if unavailable); metres."""
    folder = TIDE_GAUGE_ARCHIVE / f"NOAA_TG_{gauge_id}"
    for f in folder.glob(f"Vdatum_datums_*_{gauge_id}.json"):
        with open(f) as fh:
            return json.load(fh)
    return {}


def datum_offset_m(
    datums: dict, from_datum: str, to_datum: str, vdatums: dict | None = None
) -> tuple[float, str]:
    """
    Metres to ADD to a level referenced to from_datum to reference it to to_datum, and the source used.

    level_to = level_from + elev(from_datum) - elev(to_datum), with both elevations taken from one
    reference frame: the NOAA datums sidecar (value_STND) when it has both datums, otherwise the
    VDatum sidecar (value_NAVD88). Frames are never mixed.
    """
    if from_datum == to_datum:
        return 0.0, "same datum"
    for table_src, key, label in ((datums, "value_STND", "datums file"),
                                  (vdatums or {}, "value_NAVD88", "VDatum file")):
        table = table_src.get("datums", {})
        if from_datum in table and to_datum in table:
            return float(table[from_datum][key] - table[to_datum][key]), label
    raise KeyError(
        f"Cannot convert {from_datum} -> {to_datum}: both must be in the datums file "
        f"({list(datums.get('datums', {}))}) or the VDatum file ({list((vdatums or {}).get('datums', {}))})"
    )


def load_gauge_coordinates(gauge_id: str) -> tuple[float, float] | None:
    """
    Load gauge latitude and longitude from metadata.
    
    Parameters
    ----------
    gauge_id : str
        NOAA tide gauge ID
    
    Returns
    -------
    (lat, lon) tuple or None
        Latitude and longitude if found, None otherwise
    """
    folder = TIDE_GAUGE_ARCHIVE / f"NOAA_TG_{gauge_id}"
    for f in folder.glob(f"metadata_*_{gauge_id}.json"):
        with open(f) as fh:
            metadata = json.load(fh)
            lat = metadata.get("Latitude")
            lon = metadata.get("Longitude")
            if lat is not None and lon is not None:
                return float(lat), float(lon)
    return None


def load_tide_gauge_data(gauge_id: str) -> pd.DataFrame:
    """
    Load hourly tide gauge data (same archive layout as ENSO_Stormyness.py).

    Parameters
    ----------
    gauge_id : str
        NOAA tide gauge ID

    Returns
    -------
    pd.DataFrame
        Hourly DatetimeIndex with columns 'waterlevel' (observed, ft),
        'predicted_wl' (predicted tide, ft) and 'ntr' (observed - predicted, ft);
        converted from the archive's metres on load.
        Predictions can extend beyond the observed record (waterlevel is NaN there).
    """
    path = TIDE_GAUGE_ARCHIVE / f"NOAA_TG_{gauge_id}" / "combined_resolved.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No data found for gauge {gauge_id}: {path}")

    df = pd.read_parquet(path)
    df["t"] = pd.to_datetime(df["t"])
    df = df.sort_values("t").drop_duplicates("t").set_index("t")

    out = pd.DataFrame(
        {
            "waterlevel": pd.to_numeric(df["v_obs"], errors="coerce") * M_TO_FT,
            "predicted_wl": pd.to_numeric(df["v_pred"], errors="coerce") * M_TO_FT,
        }
    )
    out["ntr"] = out["waterlevel"] - out["predicted_wl"]
    out.index.name = "time"
    return out


def extract_predicted_tides(water_levels: pd.DataFrame) -> pd.DataFrame:
    """
    Extract predicted tides from water level dataset.

    Parameters
    ----------
    water_levels : pd.DataFrame
        Water level data loaded from tide gauge archive.
        Expected to have 'predicted_wl' or similar column.

    Returns
    -------
    pd.DataFrame
        Predicted water levels with DatetimeIndex
    """
    predicted_cols = [
        col
        for col in water_levels.columns
        if "predicted" in col.lower() or "pred" in col.lower()
    ]

    if predicted_cols:
        logging.info(f"Using column '{predicted_cols[0]}' for predicted tides")
        return water_levels[[predicted_cols[0]]].rename(
            columns={predicted_cols[0]: "predicted_wl"}
        )

    raise ValueError(
        f"No predicted tide column found in data. "
        f"Available columns: {list(water_levels.columns)}"
    )


def calculate_ntr(observed_wl: pd.Series, predicted_wl: pd.Series) -> pd.Series:
    """
    Calculate non-tidal residual (NTR).

    Parameters
    ----------
    observed_wl : pd.Series
        Observed water levels
    predicted_wl : pd.Series
        Predicted water levels (astronomical tides only)

    Returns
    -------
    pd.Series
        NTR = observed - predicted (includes meteorological effects, etc.)
    """
    return observed_wl - predicted_wl


def coming_march_end(today: date) -> date:
    """End of the March that closes the current or upcoming winter."""
    return date(today.year if today.month <= 3 else today.year + 1, 3, 31)


def upcoming_winter_year(today: date) -> int:
    """Winter label year (Oct start) of the current or upcoming winter."""
    return today.year - 1 if today.month <= 3 else today.year


def _cached_fetch(path: Path, fetch, begin: date, end: date) -> pd.DataFrame:
    """Fetch [begin, end] for anything newer than the cache, and update the cache."""
    cached = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["t", "v"])
    if len(cached):
        begin = max(begin, cached["t"].max().date())  # re-fetch last day to complete it
    if begin <= end:
        logging.info(f"Downloading {path.stem}: {begin} -> {end}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the downloader disables TLS verification
            new = fetch(begin, end)
        if not new.empty:
            new = new[["t", "v"]]
            cached = (
                pd.concat([cached, new])
                .drop_duplicates("t", keep="last")
                .sort_values("t")
                .reset_index(drop=True)
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            cached.to_parquet(path, index=False)
    return cached


def supplement_tide_gauge_data(
    gauge_id: str,
    archive: pd.DataFrame,
    datum: str,
    today: date | None = None,
) -> pd.DataFrame:
    """
    Append preliminary 6-min observations and 6-min predictions to the archive.

    Parameters
    ----------
    archive : DataFrame with columns waterlevel, predicted_wl, ntr (hourly, GMT, feet).
    datum : vertical datum of the archive (from the metadata sidecar).

    Returns
    -------
    DataFrame with the same columns. Archive rows after its last observation are
    replaced by the 6-min data; predictions run to the end of the coming March.
    """
    today = today or date.today()
    last_obs = archive["waterlevel"].dropna().index[-1]
    outdir = TEMP_DIR / f"NOAA_TG_{gauge_id}"
    req = COOPSRequest(station=gauge_id, datum=datum, time_zone="gmt", units="metric")

    obs = _cached_fetch(
        outdir / f"observed_{OBS_PRODUCT}_6min.parquet",
        lambda b, e: fetch_observed_water_levels(req, b, e, OBS_PRODUCT),
        last_obs.date(),
        today,
    )
    pred = _cached_fetch(
        outdir / f"predictions_{PRED_INTERVAL}min.parquet",
        lambda b, e: fetch_tide_predictions(req, b, e, PRED_INTERVAL),
        last_obs.date(),
        coming_march_end(today),
    )

    new = pd.DataFrame(
        {
            "waterlevel": obs.set_index("t")["v"] * M_TO_FT if len(obs) else None,
            "predicted_wl": pred.set_index("t")["v"] * M_TO_FT if len(pred) else None,
        }
    )
    new = new[new.index > last_obs]
    new["ntr"] = new["waterlevel"] - new["predicted_wl"]
    new.index.name = archive.index.name

    out = pd.concat([archive[archive.index <= last_obs], new]).sort_index().astype(float)
    logging.info(
        f"Supplemented archive (obs to {last_obs}) with {len(new):,} 6-min rows; "
        f"data now run to {out.index[-1]}"
    )
    return out

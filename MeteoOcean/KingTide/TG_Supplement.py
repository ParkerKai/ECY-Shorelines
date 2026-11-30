"""
Supplement the tide gauge archive with preliminary 6-min water levels and
6-min tide predictions (through the end of the coming March), using the
download helpers in Kai_Python/DataDownload/TideGauge.

Raw downloads are cached per gauge in TEMP_DIR; the archive itself is not
modified. Only data newer than the archive's last observation is added.
"""

import sys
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

TEMP_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\temp_TGdata"
)
OBS_PRODUCT = "water_level"  # preliminary 6-min observations
PRED_INTERVAL = "6"  # 6-min predictions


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
    archive : DataFrame with columns waterlevel, predicted_wl, ntr (hourly, GMT, metric).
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
            "waterlevel": obs.set_index("t")["v"] if len(obs) else None,
            "predicted_wl": pred.set_index("t")["v"] if len(pred) else None,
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

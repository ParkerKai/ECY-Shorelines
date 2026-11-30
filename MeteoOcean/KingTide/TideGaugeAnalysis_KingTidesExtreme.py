"""
Comprehensive tide gauge analysis: King tides detection and extreme value analysis.

Workflow:
  1. Load water level data from tide gauge archive (includes predicted tides)
  2. Extract predicted astronomical tides from dataset
  3. Detect king tides: find the 5-day period with max high-high tide range
     for three seasonal windows (Nov 15-Dec 15, Dec 15-Jan 15, Jan 15-Feb 15)
  4. Plot occurrence timing across years
  5. Analyze metrics (water level, tide range, NTR) for king tide periods
  6. Extreme value analysis (GPD) on observed water levels
  7. Plot fitted GPD curve with empirical return levels

@author: kaparker
    WA Dept. of Ecology
    kaip461@ecy.wa.gov
"""

__author__ = "Kai Parker"
__email__ = "kaip461@ecy.wa.gov"

import os
import logging
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
import seaborn as sns

import sys
import xarray as xr

sys.path.insert(0, r"C:\Users\kaip461\GitHub\Kai_Python\General_Functions")
from POT_Extremes_XR import compute_return_intervals_forwardstop_map

# ===============================================================================
# Configuration
# ===============================================================================

# Tide gauge data location
TIDE_GAUGE_ARCHIVE = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data\TideGauge\Hourly"
)

# Output directory for all results
OUTPUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\Figures"
)

# Extreme value analysis parameters
RETURN_PERIODS = np.array([1, 5, 10, 25, 50, 100])
MIN_EVENTS_PER_YEAR = 1  # ForwardStop threshold search: declustered events per year
MAX_EVENTS_PER_YEAR = 7
DECLUSTER_HOURS = 72  # Minimum separation between independent events (hours)

# King tide search: each winter (labelled by the year it starts in Oct) is searched
# from Oct 1 to Mar 31 and the top N non-overlapping 5-day periods are found automatically.
KING_TIDE_SEARCH = ((10, 1), (3, 31))
KING_TIDE_N_PERIODS = 3
KING_TIDE_MIN_SEPARATION_DAYS = 20  # Min spacing between period starts (king tides recur ~ every 29.5 d)
KING_TIDE_PERIOD_NAMES = [f"Period_{i + 1}" for i in range(KING_TIDE_N_PERIODS)]

KING_TIDE_WINDOW_DAYS = 5  # Length of each king tide period (days)
KING_TIDE_MIN_COVERAGE = 0.9  # Minimum fraction of hourly predictions in a search window
OBS_MIN_COVERAGE = 0.5  # Minimum fraction of observed hours in a king tide period

# NOAA tide gauge metadata
GAUGES = {
    "9443090": "Neah Bay",
    "9444090": "Port Angeles",
    "9444900": "Port Townsend",
    "9447130": "Seattle",
    "9446484": "Tacoma",
    "9449880": "Friday Harbor",
    "9449424": "Cherry Point",
    "9442396": "La Push",
    "9440910": "Toke Point",
    "9441102": "Westport",
    "9440581": "Cape Disappointment",
}

def _highlight_year(ax, year: Optional[int]) -> None:
    """Shade the upcoming winter on a by-year axis."""
    if year is not None:
        ax.axvspan(year - 0.5, year + 0.5, color="orange", alpha=0.25, zorder=0)


# ===============================================================================
# King Tide Detection
# ===============================================================================


class KingTideDetector:
    """Detect king tide timing from predicted tidal data."""

    def __init__(self, tide_data: pd.DataFrame):
        """
        Initialize with predicted tide data.

        Parameters
        ----------
        tide_data : pd.DataFrame
            Predicted water levels with DatetimeIndex and 'predicted_wl' column.
        """
        self.tide_data = tide_data.copy()
        self.tide_data = self.tide_data.sort_index()

    def find_king_tides(self) -> Dict[str, Dict]:
        """
        Find the king tide periods for every winter.

        Returns
        -------
        Dict[str, Dict]
            {"Period_1": {year: {...}}, ...}; periods are numbered in
            chronological order within each winter (year = winter start year).
        """
        king_tides = {name: {} for name in KING_TIDE_PERIOD_NAMES}
        predicted = self.tide_data["predicted_wl"].dropna()
        if predicted.empty:
            return king_tides

        (sm, sd), (em, ed) = KING_TIDE_SEARCH
        for year in range(predicted.index.year.min(), predicted.index.year.max() + 1):
            start = pd.Timestamp(year, sm, sd)
            end = pd.Timestamp(year + (em < sm), em, ed) + pd.Timedelta(days=1)
            if start < predicted.index[0] or end - pd.Timedelta(hours=1) > predicted.index[-1]:
                continue

            segment = predicted.loc[start : end - pd.Timedelta(minutes=1)]
            expected_hours = (end - start) / pd.Timedelta(hours=1)
            # Count distinct hours so hourly and 6-min data are treated alike
            if segment.index.floor("h").nunique() < KING_TIDE_MIN_COVERAGE * expected_hours:
                continue

            for name, info in zip(
                KING_TIDE_PERIOD_NAMES, self._find_periods_in_segment(segment)
            ):
                king_tides[name][year] = info

        return king_tides

    def _find_periods_in_segment(self, segment: pd.Series) -> List[Dict]:
        """
        Pick the top non-overlapping 5-day periods by mean daily higher-high water.

        The daily maximum predicted tide is averaged over a rolling
        KING_TIDE_WINDOW_DAYS window. Periods are chosen greedily by descending
        mean, skipping any start within KING_TIDE_MIN_SEPARATION_DAYS of one
        already chosen, and returned in chronological order.
        """
        daily_hhw = segment.resample("1D").max()
        mean_hhw = daily_hhw.rolling(KING_TIDE_WINDOW_DAYS).mean().dropna()
        starts = mean_hhw.index - pd.Timedelta(days=KING_TIDE_WINDOW_DAYS - 1)
        sep = pd.Timedelta(days=KING_TIDE_MIN_SEPARATION_DAYS)

        chosen = []
        for i in np.argsort(-mean_hhw.to_numpy()):
            if all(abs(starts[i] - c) >= sep for c in chosen):
                chosen.append(starts[i])
                if len(chosen) == KING_TIDE_N_PERIODS:
                    break

        results = []
        for period_start in sorted(chosen):
            period = segment.loc[
                period_start : period_start + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS)
            ]
            results.append(
                {
                    "start_time": period_start,
                    "peak_time": period.idxmax(),
                    "mean_hhw": mean_hhw.loc[
                        period_start + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS - 1)
                    ],
                    "range": period.max() - period.min(),
                }
            )
        return results

    def plot_king_tide_timing(
        self, king_tides: Dict[str, Dict], upcoming_year: Optional[int] = None
    ) -> plt.Figure:
        """
        Plot king tide occurrence timing for each year and period.

        Parameters
        ----------
        king_tides : Dict[str, Dict]
            Output from find_king_tides()

        Returns
        -------
        plt.Figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.viridis(np.linspace(0, 0.85, KING_TIDE_N_PERIODS))

        for window_name, color in zip(KING_TIDE_PERIOD_NAMES, colors):
            window_data = king_tides.get(window_name, {})
            years = sorted(window_data)
            days = [
                (window_data[y]["peak_time"] - pd.Timestamp(y, 10, 1)).total_seconds()
                / 86400
                for y in years
            ]
            ax.plot(years, days, "o-", color=color, alpha=0.8, label=window_name)

        # Tick labels use a non-leap reference year
        ticks = pd.to_datetime(
            ["2001-10-01", "2001-11-01", "2001-12-01", "2002-01-01",
             "2002-02-01", "2002-03-01", "2002-04-01"]
        )
        ax.set_yticks((ticks - pd.Timestamp("2001-10-01")).days)
        ax.set_yticklabels(ticks.strftime("%b %d"))
        _highlight_year(ax, upcoming_year)
        ax.set_xlabel("Winter start year (Oct)")
        ax.set_ylabel("King tide peak date")
        ax.set_title("King Tide Occurrence Timing by Year", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        return fig


# ===============================================================================
# Extreme Value Analysis (GPD)
# ===============================================================================


class ExtremeValueAnalyzer:
    """POT/GPD analysis using POT_Extremes_XR (ForwardStop threshold selection)."""

    def __init__(
        self,
        water_levels: pd.Series,
        return_periods: np.ndarray = RETURN_PERIODS,
        detrend: bool = True,
        datum: str = "",
    ):
        self.datum = datum
        wl = water_levels.dropna()
        wl = wl[~wl.index.duplicated()].sort_index()
        self.water_levels = wl
        self.return_periods = np.asarray(return_periods, float)
        self.detrend = detrend
        self.ds = None
        self.events = None

    def _to_dataarray(self) -> xr.DataArray:
        values = self.water_levels.to_numpy(float)
        if self.detrend:
            # Remove linear trend, preserving the midpoint level (as in ENSO_Stormyness.py)
            yrs = (
                self.water_levels.index - self.water_levels.index[0]
            ).total_seconds().to_numpy() / (365.2425 * 86400)
            slope = np.polyfit(yrs, values, 1)[0]
            values = values - slope * (yrs - yrs.mean())
        return xr.DataArray(
            values[None, :],
            dims=("station", "time"),
            coords={"station": ["gauge"], "time": self.water_levels.index.to_numpy()},
            name="waterlevel",
        )

    def run(self) -> xr.Dataset:
        """Select threshold (ForwardStop), decluster, and compute return levels."""
        self.da = self._to_dataarray()
        # Dense grid is appended so the fitted curve comes from the same single fit
        self.rp_dense = np.logspace(0, np.log10(max(200, self.return_periods.max())), 60)
        self.rp_all = np.unique(np.concatenate([self.return_periods, self.rp_dense]))
        self.ds, extreme_ds = compute_return_intervals_forwardstop_map(
            self.da,
            RPs=self.rp_all,
            r=f"{DECLUSTER_HOURS}h",
            l=150,
            method="both",
            fitter_method="mle",
            n_boot=200,
            exceed_per_year_min=MIN_EVENTS_PER_YEAR,
            exceed_per_year_max=MAX_EVENTS_PER_YEAR,
            decluster="peaks",
            return_extremes=True,
        )
        idx = extreme_ds["extreme_time_index"].values[0]
        idx = idx[idx >= 0]
        self.events = pd.Series(
            self.da.values[0][idx], index=pd.DatetimeIndex(self.da["time"].values[idx])
        ).sort_values(ascending=False)
        return self.ds

    @property
    def threshold(self) -> float:
        return float(self.ds["pot_threshold"].values[0])

    @property
    def events_per_year(self) -> float:
        return float(self.ds["events_per_year"].values[0])

    def return_levels(self) -> pd.DataFrame:
        """Return levels (m) for each return period: GPD and empirical."""
        df = pd.DataFrame(
            {
                "gpd": self.ds["return_level_gpd"].values[0],
                "empirical": self.ds["return_level_emp"].values[0],
            },
            index=pd.Index(self.rp_all, name="return_period_yr"),
        )
        return df.loc[df.index.isin(self.return_periods)]

    def plot_gpd_fit(self) -> plt.Figure:
        """Fitted GPD return level curve with empirical return levels as dots."""
        full = pd.Series(self.ds["return_level_gpd"].values[0], index=self.rp_all)
        rp_smooth = self.rp_dense
        rl = full.loc[rp_smooth].to_numpy()

        # Empirical: rank-based return period of declustered events
        n_years = self.events.size / self.events_per_year
        rank = np.arange(1, self.events.size + 1)
        emp_rp = (n_years + 0.12) / (rank - 0.44)  # Gringorten plotting position

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogx(rp_smooth, rl, "b-", lw=2, label="Fitted GPD")
        ax.scatter(emp_rp, self.events.values, s=25, color="gray", alpha=0.7,
                   label="Empirical (declustered events)")
        ax.axhline(self.threshold, color="k", ls=":", lw=1, label="POT threshold")
        ax.set_xlabel("Return period (years)")
        ax.set_ylabel(f"Water level (m {self.datum})" if self.datum else "Water level (m)")
        ax.set_title("GPD Fit: Extreme Water Levels", fontweight="bold")
        ax.set_xlim(left=0.5)
        ax.legend()
        ax.grid(True, alpha=0.3, which="both")
        return fig

# ===============================================================================
# Helper Functions
# ===============================================================================


def gpd_pdf(x, c, sigma):
    """PDF of generalized Pareto distribution."""
    return (1 / sigma) * (1 + c * x / sigma) ** (
        -(1 + 1 / c) if np.abs(c) > 1e-6 else -1
    )


def plot_king_tide_levels(
    king_tides: Dict[str, Dict],
    water_levels: pd.DataFrame,
    datum: str = "",
    upcoming_year: Optional[int] = None,
) -> plt.Figure:
    """
    One axis per king tide period: max predicted and max observed water level
    within the 5-day period for each year.
    """
    fig, axes = plt.subplots(
        KING_TIDE_N_PERIODS, 1, figsize=(12, 3.5 * KING_TIDE_N_PERIODS), sharex=True
    )
    for ax, name in zip(np.atleast_1d(axes), KING_TIDE_PERIOD_NAMES):
        years, pred_max, obs_max = [], [], []
        for year, info in sorted(king_tides.get(name, {}).items()):
            period = _observed_period(water_levels, info)
            years.append(year)
            pred_max.append(period["predicted_wl"].max())
            obs_max.append(period["waterlevel"].max())
        ax.plot(years, pred_max, "o-", color="tab:blue", label="Predicted (max)")
        ax.plot(years, obs_max, "o-", color="tab:red", label="Observed (max)")
        _highlight_year(ax, upcoming_year)
        ax.set_ylabel(f"Water level (m {datum})" if datum else "Water level (m)")
        ax.set_title(name.replace("_", " "), loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False)
    axes[-1].set_xlabel("Winter start year (Oct)")
    fig.tight_layout()
    return fig


def _observed_period(water_levels: pd.DataFrame, info: Dict) -> pd.DataFrame:
    """Data for a king tide period; observations are masked if hourly coverage < OBS_MIN_COVERAGE."""
    start = info["start_time"]
    p = water_levels.loc[
        start : start + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS) - pd.Timedelta(minutes=1)
    ]
    obs_hours = p["waterlevel"].dropna().index.floor("h").nunique()
    if obs_hours < OBS_MIN_COVERAGE * KING_TIDE_WINDOW_DAYS * 24:
        p = p.assign(waterlevel=np.nan, ntr=np.nan)
    return p


METRICS = {
    "max_wl": "Max water level",
    "max_tide": "Max predicted tide",
    "max_ntr": "Max NTR",
}


def king_tide_metrics(
    king_tides: Dict[str, Dict], water_levels: pd.DataFrame
) -> pd.DataFrame:
    """Per period and year: max observed WL, max predicted tide, max NTR over the 5-day period."""
    rows = []
    for name in KING_TIDE_PERIOD_NAMES:
        for year, info in sorted(king_tides.get(name, {}).items()):
            p = _observed_period(water_levels, info)
            rows.append(
                {
                    "period": name,
                    "year": year,
                    "max_wl": p["waterlevel"].max(),
                    "max_tide": p["predicted_wl"].max(),
                    "max_ntr": p["ntr"].max(),
                }
            )
    return pd.DataFrame(rows)


def plot_king_tide_metric_boxplots(metrics: pd.DataFrame, datum: str = "") -> plt.Figure:
    """One axis per metric; one box per king tide period, sampled over all years."""
    fig, axes = plt.subplots(1, len(METRICS), figsize=(5 * len(METRICS), 5))
    for ax, (col, title) in zip(axes, METRICS.items()):
        data = [metrics.loc[metrics["period"] == n, col].dropna() for n in KING_TIDE_PERIOD_NAMES]
        ax.boxplot(data, tick_labels=[n.replace("_", " ") for n in KING_TIDE_PERIOD_NAMES])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(f"Water level (m {datum})" if datum and col != "max_ntr" else "Water level (m)")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_king_tide_metric_timeseries(
    metrics: pd.DataFrame, datum: str = "", upcoming_year: Optional[int] = None
) -> plt.Figure:
    """One axis per metric; one line per king tide period across years."""
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(12, 3.5 * len(METRICS)), sharex=True)
    colors = plt.cm.viridis(np.linspace(0, 0.85, KING_TIDE_N_PERIODS))
    for ax, (col, title) in zip(axes, METRICS.items()):
        for name, color in zip(KING_TIDE_PERIOD_NAMES, colors):
            d = metrics[metrics["period"] == name]
            ax.plot(d["year"], d[col], "o-", color=color, alpha=0.8, label=name.replace("_", " "))
        _highlight_year(ax, upcoming_year)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(f"Water level (m {datum})" if datum and col != "max_ntr" else "Water level (m)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=KING_TIDE_N_PERIODS, frameon=False)
    axes[-1].set_xlabel("Winter start year (Oct)")
    fig.tight_layout()
    return fig


def upcoming_king_tides(
    king_tides: Dict[str, Dict],
    water_levels: pd.DataFrame,
    metrics: pd.DataFrame,
    upcoming_year: int,
    now: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """King tide periods of the upcoming winter, compared with the same period in past winters."""
    now = now or pd.Timestamp.utcnow().tz_localize(None)
    hist = metrics[metrics["year"] < upcoming_year]
    rows = []
    for name in KING_TIDE_PERIOD_NAMES:
        info = king_tides.get(name, {}).get(upcoming_year)
        if info is None:
            continue
        period = water_levels.loc[
            info["start_time"] : info["start_time"] + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS)
        ]
        past = hist.loc[hist["period"] == name, "max_tide"].dropna()
        max_tide = period["predicted_wl"].max()
        end = info["start_time"] + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS)
        rows.append(
            {
                "period": name,
                "start": info["start_time"],
                "peak_time": info["peak_time"],
                "max_tide": max_tide,
                "mean_hhw": info["mean_hhw"],
                "hist_mean_max_tide": past.mean(),
                "hist_max_tide": past.max(),
                "percentile_vs_hist": 100 * (past < max_tide).mean() if len(past) else np.nan,
                "status": "past" if end < now else "in progress" if info["start_time"] <= now else "upcoming",
                "max_observed_so_far": period["waterlevel"].max(),
            }
        )
    return pd.DataFrame(rows)


def plot_upcoming_winter(
    king_tides: Dict[str, Dict],
    water_levels: pd.DataFrame,
    upcoming_year: int,
    datum: str = "",
    now: Optional[pd.Timestamp] = None,
) -> plt.Figure:
    """Predicted (and observed so far) water level for the upcoming winter with king tide periods shaded."""
    now = now or pd.Timestamp.utcnow().tz_localize(None)
    (sm, sd), (em, ed) = KING_TIDE_SEARCH
    start = pd.Timestamp(upcoming_year, sm, sd)
    end = pd.Timestamp(upcoming_year + (em < sm), em, ed) + pd.Timedelta(days=1)
    w = water_levels.loc[start:end]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(w.index, w["predicted_wl"], color="tab:blue", lw=0.6, label="Predicted")
    ax.plot(w.index, w["waterlevel"], color="tab:red", lw=0.6, alpha=0.8, label="Observed")
    for name in KING_TIDE_PERIOD_NAMES:
        info = king_tides.get(name, {}).get(upcoming_year)
        if info is None:
            continue
        s = info["start_time"]
        ax.axvspan(s, s + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS), color="orange", alpha=0.3)
        peak = w["predicted_wl"].loc[s : s + pd.Timedelta(days=KING_TIDE_WINDOW_DAYS)].max()
        ax.annotate(
            f"{name.replace('_', ' ')}\n{info['peak_time']:%b %d}\n{peak:.2f} m",
            (info["peak_time"], peak),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    if start <= now <= end:
        ax.axvline(now, color="k", ls="--", lw=1, label="Now")
    ax.set_ylabel(f"Water level (m {datum})" if datum else "Water level (m)")
    ax.set_title(f"King Tides: Winter {upcoming_year}-{upcoming_year + 1}", fontweight="bold")
    ax.set_ylim(top=w["predicted_wl"].max() + 0.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", ncol=3)
    fig.tight_layout()
    return fig


def load_gauge_datum(gauge_id: str) -> str:
    """Read the vertical datum from the metadata_*_<id>.json sidecar ('' if unavailable)."""
    folder = TIDE_GAUGE_ARCHIVE / f"NOAA_TG_{gauge_id}"
    for f in folder.glob(f"metadata_*_{gauge_id}.json"):
        with open(f) as fh:
            return str(json.load(fh).get("Datum", ""))
    return ""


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
        Hourly DatetimeIndex with columns 'waterlevel' (observed, m),
        'predicted_wl' (predicted tide, m) and 'ntr' (observed - predicted, m).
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
            "waterlevel": pd.to_numeric(df["v_obs"], errors="coerce"),
            "predicted_wl": pd.to_numeric(df["v_pred"], errors="coerce"),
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
    # Look for predicted tide column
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

    # If no predicted column, raise error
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


# ===============================================================================
# Main Analysis Workflow
# ===============================================================================


def run_analysis(gauge_id: str):
    """
    Run complete analysis for a tide gauge.

    Parameters
    ----------
    gauge_id : str
        NOAA tide gauge ID
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    gauge_name = GAUGES.get(gauge_id, gauge_id)
    logging.info(f"Starting analysis for {gauge_name} ({gauge_id})")

    # Load data
    logging.info("Loading water level data...")
    water_levels = load_tide_gauge_data(gauge_id)

    # Extract predicted tides, limited to the observed record
    logging.info("Extracting predicted tides from dataset...")
    observed = water_levels["waterlevel"].dropna()
    predicted_wl = extract_predicted_tides(water_levels).loc[
        observed.index[0] : observed.index[-1]
    ]

    # Detect king tides
    logging.info("Detecting king tides...")
    detector = KingTideDetector(predicted_wl)
    king_tides = detector.find_king_tides()

    # Plot king tide timing
    fig = detector.plot_king_tide_timing(king_tides)
    output_file = OUTPUT_DIR / f"{gauge_id}_king_tide_timing.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    logging.info(f"Saved: {output_file}")
    plt.close(fig)

    fig = plot_king_tide_levels(king_tides, water_levels, load_gauge_datum(gauge_id))
    output_file = OUTPUT_DIR / f"{gauge_id}_king_tide_levels.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    logging.info(f"Saved: {output_file}")
    plt.close(fig)

    # Extreme value analysis
    logging.info("Running extreme value analysis...")
    wl_series = observed

    analyzer = ExtremeValueAnalyzer(wl_series, datum=load_gauge_datum(gauge_id))
    analyzer.run()
    logging.info(f"Return levels:\n{analyzer.return_levels()}")

    # Plot GPD fit
    fig = analyzer.plot_gpd_fit()
    output_file = OUTPUT_DIR / f"{gauge_id}_gpd_fit.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    logging.info(f"Saved: {output_file}")
    plt.close(fig)

    logging.info("Analysis complete!")


if __name__ == "__main__":
    # Example: analyze Seattle tide gauge
    gauge_id = "9449424"
    run_analysis(gauge_id)

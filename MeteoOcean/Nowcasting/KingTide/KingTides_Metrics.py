"""
King Tides Metrics: Detailed analysis of water levels, tides, and NTR within king tide periods.

Provides functions to:
  - Extract metrics for each king tide period (observed, predicted, NTR)
  - Create boxplots comparing periods and years
  - Generate time series plots of metrics evolution
  - Export metrics to CSV for further analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import timedelta

# ===============================================================================
# King Tide Metrics Extractor
# ===============================================================================


class KingTideMetricsExtractor:
    """Extract water level, tide, and NTR metrics from king tide periods."""

    def __init__(
        self,
        observed_wl: pd.Series,
        predicted_wl: pd.Series,
        king_tides_dict: Dict[str, Dict],
    ):
        """
        Initialize metrics extractor.

        Parameters
        ----------
        observed_wl : pd.Series
            Observed water levels with DatetimeIndex
        predicted_wl : pd.Series
            Predicted water levels with DatetimeIndex
        king_tides_dict : Dict[str, Dict]
            Output from KingTideDetector.find_king_tides()
        """
        self.observed_wl = observed_wl.sort_index()
        self.predicted_wl = predicted_wl.sort_index()
        self.king_tides = king_tides_dict

        # Calculate NTR (non-tidal residual)
        self.ntr = self.observed_wl - self.predicted_wl

    def extract_metrics(self) -> Dict[str, pd.DataFrame]:
        """
        Extract metrics for each king tide period and year.

        Returns
        -------
        Dict[str, pd.DataFrame]
            For each window: DataFrame with columns
            [year, max_wl_obs, mean_wl_obs, min_wl_obs, max_wl_pred, mean_wl_pred,
             max_tide_range, max_ntr, mean_ntr, range_ntr]
        """
        metrics_dict = {}

        for window, year_data in self.king_tides.items():
            if not year_data:
                continue

            metrics_list = []

            for year, info in year_data.items():
                start = info["start_time"]
                end = start + timedelta(days=5)

                # Extract data for this period
                mask_obs = (self.observed_wl.index >= start) & (self.observed_wl.index < end)
                mask_pred = (self.predicted_wl.index >= start) & (self.predicted_wl.index < end)
                mask_ntr = (self.ntr.index >= start) & (self.ntr.index < end)

                obs_period = self.observed_wl[mask_obs]
                pred_period = self.predicted_wl[mask_pred]
                ntr_period = self.ntr[mask_ntr]

                metrics = {
                    "year": year,
                    "window": window,
                    "max_wl_obs": obs_period.max() if len(obs_period) > 0 else np.nan,
                    "mean_wl_obs": obs_period.mean() if len(obs_period) > 0 else np.nan,
                    "min_wl_obs": obs_period.min() if len(obs_period) > 0 else np.nan,
                    "max_wl_pred": pred_period.max() if len(pred_period) > 0 else np.nan,
                    "mean_wl_pred": pred_period.mean() if len(pred_period) > 0 else np.nan,
                    "max_tide_range": (
                        pred_period.max() - pred_period.min() if len(pred_period) > 1 else np.nan
                    ),
                    "max_ntr": ntr_period.max() if len(ntr_period) > 0 else np.nan,
                    "min_ntr": ntr_period.min() if len(ntr_period) > 0 else np.nan,
                    "mean_ntr": ntr_period.mean() if len(ntr_period) > 0 else np.nan,
                    "range_ntr": (
                        ntr_period.max() - ntr_period.min() if len(ntr_period) > 1 else np.nan
                    ),
                }
                metrics_list.append(metrics)

            if metrics_list:
                metrics_dict[window] = pd.DataFrame(metrics_list)

        return metrics_dict

    def plot_metrics_boxplot(
        self, metrics_dict: Dict[str, pd.DataFrame], output_path: Optional[Path] = None
    ) -> plt.Figure:
        """
        Create boxplots of king tide metrics.

        Parameters
        ----------
        metrics_dict : Dict[str, pd.DataFrame]
            Output from extract_metrics()
        output_path : Optional[Path]
            If provided, save figure to this path

        Returns
        -------
        plt.Figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle("King Tide Metrics Comparison (All Years)", fontsize=14, fontweight="bold")

        metrics_to_plot = [
            ("max_wl_obs", "Max Observed WL (m)"),
            ("max_wl_pred", "Max Predicted WL (m)"),
            ("max_ntr", "Max NTR (m)"),
            ("max_tide_range", "Max Tide Range (m)"),
            ("mean_ntr", "Mean NTR (m)"),
            ("range_ntr", "NTR Range (m)"),
        ]

        axes = axes.flatten()

        for ax, (metric_col, metric_label) in zip(axes, metrics_to_plot):
            # Prepare data for boxplot
            data_to_plot = []
            labels = []

            for window in sorted(metrics_dict.keys()):
                df = metrics_dict[window]
                if metric_col in df.columns:
                    data_to_plot.append(df[metric_col].dropna().values)
                    labels.append(window.split("_")[1] + "_" + window.split("_")[2])

            if data_to_plot:
                ax.boxplot(data_to_plot, tick_labels=labels)
                ax.set_ylabel(metric_label)
                ax.grid(True, alpha=0.3, axis="y")
                ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {output_path}")

        return fig

    def plot_metrics_timeseries(
        self, metrics_dict: Dict[str, pd.DataFrame], output_path: Optional[Path] = None
    ) -> plt.Figure:
        """
        Create time series plots of king tide metrics across years.

        Parameters
        ----------
        metrics_dict : Dict[str, pd.DataFrame]
            Output from extract_metrics()
        output_path : Optional[Path]
            If provided, save figure to this path

        Returns
        -------
        plt.Figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("King Tide Metrics Time Series (1995-2026)", fontsize=14, fontweight="bold")

        metrics_to_plot = [
            ("max_wl_obs", "Max Observed WL (m)"),
            ("max_wl_pred", "Max Predicted WL (m)"),
            ("max_ntr", "Max NTR (m)"),
            ("max_tide_range", "Max Tide Range (m)"),
            ("mean_ntr", "Mean NTR (m)"),
            ("range_ntr", "NTR Range (m)"),
        ]

        colors = plt.cm.Set1(np.linspace(0, 1, len(metrics_dict)))
        axes = axes.flatten()

        for ax, (metric_col, metric_label) in zip(axes, metrics_to_plot):
            for color, (window, df) in zip(colors, metrics_dict.items()):
                if metric_col in df.columns:
                    # Sort by year for proper line plotting
                    df_sorted = df.sort_values("year")
                    ax.plot(
                        df_sorted["year"],
                        df_sorted[metric_col],
                        marker="o",
                        label=window.split("_")[1] + "_" + window.split("_")[2],
                        alpha=0.7,
                        color=color,
                    )

            ax.set_xlabel("Year")
            ax.set_ylabel(metric_label)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {output_path}")

        return fig

    def plot_metrics_violin(
        self, metrics_dict: Dict[str, pd.DataFrame], output_path: Optional[Path] = None
    ) -> plt.Figure:
        """
        Create violin plots showing distribution of metrics for each king tide period.

        Parameters
        ----------
        metrics_dict : Dict[str, pd.DataFrame]
            Output from extract_metrics()
        output_path : Optional[Path]
            If provided, save figure to this path

        Returns
        -------
        plt.Figure
        """
        # Combine all data with window labels
        combined_data = []
        for window, df in metrics_dict.items():
            df_copy = df.copy()
            df_copy["period"] = window.split("_")[1] + "_" + window.split("_")[2]
            combined_data.append(df_copy)

        df_combined = pd.concat(combined_data, ignore_index=True)

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle("King Tide Metrics Distribution by Period", fontsize=14, fontweight="bold")

        metrics_to_plot = [
            ("max_wl_obs", "Max Observed WL (m)"),
            ("max_wl_pred", "Max Predicted WL (m)"),
            ("max_ntr", "Max NTR (m)"),
            ("max_tide_range", "Max Tide Range (m)"),
            ("mean_ntr", "Mean NTR (m)"),
            ("range_ntr", "NTR Range (m)"),
        ]

        axes = axes.flatten()

        for ax, (metric_col, metric_label) in zip(axes, metrics_to_plot):
            if metric_col in df_combined.columns:
                sns.violinplot(data=df_combined, x="period", y=metric_col, ax=ax)
                ax.set_xlabel("King Tide Period")
                ax.set_ylabel(metric_label)
                ax.tick_params(axis="x", rotation=45)
                ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {output_path}")

        return fig

    def export_to_csv(
        self, metrics_dict: Dict[str, pd.DataFrame], output_dir: Path
    ) -> None:
        """
        Export metrics to CSV files.

        Parameters
        ----------
        metrics_dict : Dict[str, pd.DataFrame]
            Output from extract_metrics()
        output_dir : Path
            Directory to save CSV files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for window, df in metrics_dict.items():
            filename = output_dir / f"king_tides_metrics_{window}.csv"
            df.to_csv(filename, index=False)
            print(f"Saved: {filename}")

        # Also save combined metrics
        combined_data = []
        for window, df in metrics_dict.items():
            df_copy = df.copy()
            df_copy["period"] = window
            combined_data.append(df_copy)

        df_combined = pd.concat(combined_data, ignore_index=True)
        filename = output_dir / "king_tides_metrics_all.csv"
        df_combined.to_csv(filename, index=False)
        print(f"Saved: {filename}")


# ===============================================================================
# Statistical Analysis Functions
# ===============================================================================


def compute_metrics_summary(metrics_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute summary statistics for king tide metrics.

    Parameters
    ----------
    metrics_dict : Dict[str, pd.DataFrame]
        Output from KingTideMetricsExtractor.extract_metrics()

    Returns
    -------
    pd.DataFrame
        Summary statistics by period
    """
    summary_data = []

    for window, df in metrics_dict.items():
        for col in df.select_dtypes(include=[np.number]).columns:
            if col == "year":
                continue

            stats = {
                "period": window,
                "metric": col,
                "mean": df[col].mean(),
                "std": df[col].std(),
                "min": df[col].min(),
                "25%": df[col].quantile(0.25),
                "median": df[col].median(),
                "75%": df[col].quantile(0.75),
                "max": df[col].max(),
                "n_years": df[col].notna().sum(),
            }
            summary_data.append(stats)

    return pd.DataFrame(summary_data)


def detect_trends(metrics_dict: Dict[str, pd.DataFrame]) -> Dict:
    """
    Detect linear trends in king tide metrics over time.

    Parameters
    ----------
    metrics_dict : Dict[str, pd.DataFrame]
        Output from KingTideMetricsExtractor.extract_metrics()

    Returns
    -------
    Dict
        Trend statistics for each metric and period
    """
    from scipy import stats

    trends = {}

    for window, df in metrics_dict.items():
        window_trends = {}

        for col in df.select_dtypes(include=[np.number]).columns:
            if col == "year":
                continue

            # Only use non-NaN data
            valid_idx = df[col].notna()
            x = df.loc[valid_idx, "year"].values
            y = df.loc[valid_idx, col].values

            if len(x) > 2:
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                window_trends[col] = {
                    "slope": slope,
                    "intercept": intercept,
                    "r_squared": r_value ** 2,
                    "p_value": p_value,
                    "significant": p_value < 0.05,
                }

        trends[window] = window_trends

    return trends


def plot_trends(
    metrics_dict: Dict[str, pd.DataFrame],
    trends: Dict,
    metric_col: str = "max_wl_obs",
    output_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Plot trends with fitted lines.

    Parameters
    ----------
    metrics_dict : Dict[str, pd.DataFrame]
        Output from extract_metrics()
    trends : Dict
        Output from detect_trends()
    metric_col : str
        Which metric to plot
    output_path : Optional[Path]
        If provided, save figure to this path

    Returns
    -------
    plt.Figure
    """
    from scipy import stats

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"King Tide Trends: {metric_col}", fontsize=14, fontweight="bold")

    colors = plt.cm.Set1(np.linspace(0, 1, 3))

    for ax, (window, color) in zip(axes, zip(sorted(metrics_dict.keys()), colors)):
        df = metrics_dict[window]

        # Remove NaN values
        valid_idx = df[metric_col].notna()
        x = df.loc[valid_idx, "year"].values
        y = df.loc[valid_idx, metric_col].values

        # Plot data
        ax.scatter(x, y, s=50, alpha=0.6, color=color, label="Data")

        # Plot trend line
        if len(x) > 2:
            slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
            x_line = np.array([x.min(), x.max()])
            y_line = intercept + slope * x_line
            ax.plot(
                x_line,
                y_line,
                "k--",
                linewidth=2,
                label=f"Trend (slope={slope:.4f}, p={p_value:.3f})",
            )

        ax.set_xlabel("Year")
        ax.set_ylabel(metric_col)
        ax.set_title(window.split("_")[1] + "_" + window.split("_")[2])
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {output_path}")

    return fig

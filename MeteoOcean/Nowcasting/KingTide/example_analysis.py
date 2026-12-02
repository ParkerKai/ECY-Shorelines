"""
Example Usage: Complete King Tides and Extreme Value Analysis Workflow

This script demonstrates the full analysis workflow with example data.
Run this to see how to use all components of the analysis toolkit.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from TideGaugeAnalysis_KingTidesExtreme import (
    KingTideDetector,
    ExtremeValueAnalyzer,
)
from KingTides_Metrics import (
    KingTideMetricsExtractor,
    compute_metrics_summary,
    detect_trends,
    plot_trends,
)

# ===============================================================================
# Configuration
# ===============================================================================

OUTPUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\Figures"
)
GAUGES = {"9447130": "Seattle"}

# Example gauge ID (Seattle)
GAUGE_ID = "9447130"
GAUGE_NAME = GAUGES[GAUGE_ID]

# Output paths
ANALYSIS_OUTPUT = OUTPUT_DIR / GAUGE_ID
ANALYSIS_OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print(f"EXAMPLE: King Tides & Extreme Value Analysis for {GAUGE_NAME}")
print("=" * 80)

# ===============================================================================
# STEP 1: GENERATE EXAMPLE DATA
# ===============================================================================

print("\n[1] Generating example data...")

# Create synthetic water level time series with realistic tidal characteristics
dates = pd.date_range("2010-01-01", "2025-12-31", freq="6h")
n = len(dates)

# Tidal signal (combined constituents)
t = np.arange(n) / (365.25 * 4)  # Time in years, with 6h sampling
tide = (
    0.5 * np.sin(2 * np.pi * t * 1)  # Semi-diurnal
    + 0.3 * np.sin(2 * np.pi * t * 0.5)  # Diurnal
    + 0.1 * np.sin(2 * np.pi * t / 18.61)  # 18.61-year nodal cycle
)

# Non-tidal residual (wind, pressure, etc.)
ntr = np.random.normal(0, 0.05, n) + 0.01 * np.sin(2 * np.pi * t / 365.25)

# Sea-level rise trend
slr_trend = 0.004 * t  # ~4mm/year

# Observed water level
observed_wl = tide + ntr + slr_trend

# Predicted water level (without NTR and trend)
predicted_wl = tide

# Create DataFrames
obs_series = pd.Series(observed_wl, index=dates, name="waterlevel")
pred_series = pd.Series(predicted_wl, index=dates, name="predicted_wl")

print(f"  - Generated {len(dates)} water level records")
print(f"  - Date range: {dates[0]} to {dates[-1]}")
print(f"  - Mean water level: {obs_series.mean():.3f} m")
print(f"  - Tidal range: {obs_series.max() - obs_series.min():.3f} m")

# ===============================================================================
# STEP 2: DETECT KING TIDES
# ===============================================================================

print("\n[2] Detecting king tides...")

# Create detector with predicted tides
tide_df = pd.DataFrame({"predicted_wl": pred_series})
detector = KingTideDetector(tide_df)
king_tides = detector.find_king_tides()

print("King tides detected:")
for window, data in king_tides.items():
    n_years = len(data)
    if n_years > 0:
        ranges = [info["range"] for info in data.values()]
        print(f"  {window}: {n_years} years, range = {np.mean(ranges):.3f} ± {np.std(ranges):.3f} m")

# Plot king tide timing
fig = detector.plot_king_tide_timing(king_tides)
fig_path = ANALYSIS_OUTPUT / f"{GAUGE_ID}_king_tide_timing.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"  Saved: {fig_path}")
plt.close(fig)

# ===============================================================================
# STEP 3: EXTRACT KING TIDE METRICS
# ===============================================================================

print("\n[3] Extracting king tide metrics...")

extractor = KingTideMetricsExtractor(obs_series, pred_series, king_tides)
metrics_dict = extractor.extract_metrics()

# Print summary
for window, metrics_df in metrics_dict.items():
    print(f"\n  {window}:")
    print(f"    Years analyzed: {metrics_df['year'].min():.0f} - {metrics_df['year'].max():.0f}")
    print(f"    Max observed WL: {metrics_df['max_wl_obs'].mean():.3f} ± {metrics_df['max_wl_obs'].std():.3f} m")
    print(f"    Max tide range: {metrics_df['max_tide_range'].mean():.3f} ± {metrics_df['max_tide_range'].std():.3f} m")
    print(f"    Max NTR: {metrics_df['max_ntr'].mean():.3f} ± {metrics_df['max_ntr'].std():.3f} m")

# ===============================================================================
# STEP 4: PLOT KING TIDE METRICS
# ===============================================================================

print("\n[4] Creating metrics visualizations...")

# Boxplots
fig = extractor.plot_metrics_boxplot(metrics_dict)
fig_path = ANALYSIS_OUTPUT / f"{GAUGE_ID}_metrics_boxplot.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"  Saved boxplots: {fig_path}")
plt.close(fig)

# Time series
fig = extractor.plot_metrics_timeseries(metrics_dict)
fig_path = ANALYSIS_OUTPUT / f"{GAUGE_ID}_metrics_timeseries.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"  Saved time series: {fig_path}")
plt.close(fig)

# Violin plots
fig = extractor.plot_metrics_violin(metrics_dict)
fig_path = ANALYSIS_OUTPUT / f"{GAUGE_ID}_metrics_violin.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"  Saved violin plots: {fig_path}")
plt.close(fig)

# ===============================================================================
# STEP 5: TREND ANALYSIS
# ===============================================================================

print("\n[5] Analyzing trends...")

trends = detect_trends(metrics_dict)

for window, window_trends in trends.items():
    print(f"\n  {window}:")
    for metric, trend_stats in window_trends.items():
        if trend_stats["significant"]:
            print(f"    {metric}: slope = {trend_stats['slope']:+.5f}/year (p={trend_stats['p_value']:.4f}) **")
        else:
            print(f"    {metric}: slope = {trend_stats['slope']:+.5f}/year (p={trend_stats['p_value']:.4f})")

# Plot trends
fig = plot_trends(metrics_dict, trends, metric_col="max_wl_obs")
fig_path = ANALYSIS_OUTPUT / f"{GAUGE_ID}_trends_max_wl_obs.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"\n  Saved trend plots: {fig_path}")
plt.close(fig)

# ===============================================================================
# STEP 6: EXPORT METRICS
# ===============================================================================

print("\n[6] Exporting metrics to CSV...")

extractor.export_to_csv(metrics_dict, ANALYSIS_OUTPUT)

# Export summary statistics
summary_stats = compute_metrics_summary(metrics_dict)
summary_path = ANALYSIS_OUTPUT / "metrics_summary_statistics.csv"
summary_stats.to_csv(summary_path, index=False)
print(f"  Saved summary statistics: {summary_path}")

# ===============================================================================
# STEP 7: EXTREME VALUE ANALYSIS
# ===============================================================================

print("\n[7] Running extreme value analysis...")

analyzer = ExtremeValueAnalyzer(obs_series, threshold_percentile=90)

# Decluster
analyzer.decluster_exceedances(min_hours=72)
print(f"  Total exceedances: {len(analyzer.exceedances)}")
print(f"  Declustered events: {len(analyzer.declustered_exceedances)}")
print(f"  Threshold (90th percentile): {analyzer.threshold:.3f} m")

# Fit GPD
analyzer.fit_gpd()
print(f"  Shape parameter (ξ): {analyzer.gpd_params['shape']:.4f}")
print(f"  Scale parameter (σ): {analyzer.gpd_params['scale']:.4f}")

# Compute return levels
return_periods = np.array([1, 2, 5, 10, 20, 50, 100])
return_levels = analyzer.compute_return_levels(return_periods)

print("\n  Return Level Estimates:")
for rp, rl in return_levels.items():
    print(f"    {rp:3.0f}-year: {rl:.3f} m")

# ===============================================================================
# STEP 8: PLOT GPD ANALYSIS
# ===============================================================================

print("\n[8] Creating GPD analysis plots...")

fig = analyzer.plot_gpd_fit(return_periods)
fig_path = ANALYSIS_OUTPUT / f"{GAUGE_ID}_gpd_fit.png"
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"  Saved: {fig_path}")
plt.close(fig)

# ===============================================================================
# SUMMARY
# ===============================================================================

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

print(f"\nAll outputs saved to: {ANALYSIS_OUTPUT}")
print("\nGenerated files:")
print(f"  - {GAUGE_ID}_king_tide_timing.png")
print(f"  - {GAUGE_ID}_metrics_boxplot.png")
print(f"  - {GAUGE_ID}_metrics_timeseries.png")
print(f"  - {GAUGE_ID}_metrics_violin.png")
print(f"  - {GAUGE_ID}_trends_max_wl_obs.png")
print(f"  - {GAUGE_ID}_gpd_fit.png")
print(f"  - king_tides_metrics_*.csv (CSV exports)")
print(f"  - metrics_summary_statistics.csv")

print("\n" + "=" * 80)

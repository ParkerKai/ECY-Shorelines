"""
Interactive Jupyter-style script for King Tides and Extreme Value Analysis.

Run this script interactively to:
1. Select a tide gauge by NOAA ID
2. Load water level data
3. Detect king tides for three seasonal periods
4. Create boxplots of king tide metrics
5. Plot metrics across years
6. Perform extreme value analysis (GPD)
"""

from datetime import date
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging

from TG_Supplement import supplement_tide_gauge_data, upcoming_winter_year
from TideGaugeAnalysis_KingTidesExtreme import (
    GAUGES,
    OUTPUT_DIR,
    KingTideDetector,
    ExtremeValueAnalyzer,
    load_tide_gauge_data,
    load_gauge_datum,
    plot_king_tide_levels,
    king_tide_metrics,
    plot_king_tide_metric_boxplots,
    plot_king_tide_metric_timeseries,
    upcoming_king_tides,
    plot_upcoming_winter,
    extract_predicted_tides,
    calculate_ntr,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ===============================================================================
# STEP 1: SELECT TIDE GAUGE
# ===============================================================================

print("\n" + "=" * 70)
print("TIDE GAUGE ANALYSIS: KING TIDES & EXTREME VALUES")
print("=" * 70)

print("\nAvailable NOAA Tide Gauges:")
for gauge_id, name in GAUGES.items():
    print(f"  {gauge_id}: {name}")

# Interactive selection
gauge_id = input("\nEnter tide gauge ID: ").strip()

if gauge_id not in GAUGES:
    print(f"ERROR: Unknown gauge ID '{gauge_id}'")
    exit(1)

gauge_name = GAUGES[gauge_id]
print(f"\nSelected: {gauge_name} ({gauge_id})")

# ===============================================================================
# STEP 2: LOAD DATA
# ===============================================================================

print("\nLoading water level data...")
try:
    water_levels = load_tide_gauge_data(gauge_id)
    print(
        f"Loaded {len(water_levels)} records from {water_levels.index[0]} to {water_levels.index[-1]}"
    )
except Exception as e:
    print(f"ERROR loading data: {e}")
    exit(1)

# Supplement with preliminary 6-min observations and predictions through the coming March
print("\nSupplementing archive with preliminary 6-min data and future predictions...")
datum = load_gauge_datum(gauge_id)
logging.basicConfig(level=logging.INFO, format="%(message)s")
water_levels = supplement_tide_gauge_data(gauge_id, water_levels, datum)
upcoming_year = upcoming_winter_year(date.today())
print(f"Data now run from {water_levels.index[0]} to {water_levels.index[-1]}")
print(f"Last observation: {water_levels['waterlevel'].dropna().index[-1]}")


# ===============================================================================
# STEP 3: KING TIDE DETECTION
# ===============================================================================

print("\n" + "-" * 70)
print("KING TIDE ANALYSIS")
print("-" * 70)

# Extract predicted tides from dataset
print("Extracting predicted tides...")
try:
    predicted_wl = extract_predicted_tides(water_levels).loc[
        water_levels["waterlevel"].dropna().index[0] :
    ]
    print(f"✓ Found predicted tides column")
except ValueError as e:
    print(f"ERROR: {e}")
    exit(1)

# Create detector
detector = KingTideDetector(predicted_wl)
king_tides = detector.find_king_tides()

print("\nKing Tides Found:")
for window, data in king_tides.items():
    print(f"\n{window}:")
    if data:
        df = pd.DataFrame(data).T
        df.index.name = "Year"
        print(df)
    else:
        print("  No data")

# Plot king tide timing
print("\nCreating king tide timing plot...")
fig = detector.plot_king_tide_timing(king_tides, upcoming_year)
output_file = OUTPUT_DIR / f"{gauge_id}_king_tide_timing.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
print(f"Saved: {output_file}")
plt.close(fig)

# Max predicted vs observed water level in each king tide period, by year
print("\nCreating king tide water level plot...")
fig = plot_king_tide_levels(king_tides, water_levels, datum, upcoming_year)
output_file = OUTPUT_DIR / f"{gauge_id}_king_tide_levels.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
print(f"Saved: {output_file}")
plt.close(fig)

# ===============================================================================
# STEP 4: KING TIDE METRICS (BOXPLOT AND ACROSS YEARS)
# ===============================================================================

print("\n" + "-" * 70)
print("KING TIDE METRICS")
print("-" * 70)

metrics = king_tide_metrics(king_tides, water_levels)
print(metrics.groupby("period")[["max_wl", "max_tide", "max_ntr"]].describe().T)
metrics.to_csv(OUTPUT_DIR / f"{gauge_id}_king_tide_metrics.csv", index=False)

# The upcoming winter is highlighted on the by-year plots but kept out of the boxplot sample
for fig, suffix in [
    (
        plot_king_tide_metric_boxplots(metrics[metrics["year"] < upcoming_year], datum),
        "king_tide_metrics_boxplot",
    ),
    (
        plot_king_tide_metric_timeseries(metrics, datum, upcoming_year),
        "king_tide_metrics_timeseries",
    ),
]:
    output_file = OUTPUT_DIR / f"{gauge_id}_{suffix}.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_file}")
    plt.close(fig)

# ===============================================================================
# STEP 5: UPCOMING KING TIDES
# ===============================================================================

print("\n" + "-" * 70)
print(f"UPCOMING KING TIDES: WINTER {upcoming_year}-{upcoming_year + 1}")
print("-" * 70)

upcoming = upcoming_king_tides(king_tides, water_levels, metrics, upcoming_year)
print(upcoming.round(3).to_string(index=False))
upcoming.to_csv(OUTPUT_DIR / f"{gauge_id}_upcoming_king_tides.csv", index=False)

fig = plot_upcoming_winter(king_tides, water_levels, upcoming_year, datum)
output_file = OUTPUT_DIR / f"{gauge_id}_upcoming_king_tides.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
print(f"Saved: {output_file}")
plt.close(fig)

# ===============================================================================
# STEP 6: EXTREME VALUE ANALYSIS
# ===============================================================================

print("\n" + "-" * 70)
print("EXTREME VALUE ANALYSIS (GPD)")
print("-" * 70)

# Observed water levels only (predictions extend before the observed record)
wl_series = water_levels["waterlevel"].dropna()

print(
    f"\nRunning extreme value analysis on {len(wl_series)} water level observations..."
)
print(f"Date range: {wl_series.index[0]} to {wl_series.index[-1]}")

# ForwardStop threshold selection, 72 h peaks declustering (POT_Extremes_XR)
print("Selecting POT threshold and fitting GPD (ForwardStop)...")
analyzer = ExtremeValueAnalyzer(wl_series, datum=load_gauge_datum(gauge_id))
analyzer.run()
print(f"  Threshold: {analyzer.threshold:.3f} m")
print(f"  Events per year: {analyzer.events_per_year:.2f} ({len(analyzer.events)} events)")
print("\nReturn Level Estimates (m):")
print(analyzer.return_levels().round(3))

# Plot GPD
print("\nCreating GPD fit plot...")
fig = analyzer.plot_gpd_fit()
output_file = OUTPUT_DIR / f"{gauge_id}_gpd_fit.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
print(f"Saved: {output_file}")
plt.close(fig)

# ===============================================================================
# SUMMARY
# ===============================================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nAll outputs saved to: {OUTPUT_DIR}")
print("\nGenerated files:")
print(f"  - {gauge_id}_king_tide_timing.png")
print(f"  - {gauge_id}_king_tide_levels.png")
print(f"  - {gauge_id}_king_tide_metrics_boxplot.png")
print(f"  - {gauge_id}_king_tide_metrics_timeseries.png")
print(f"  - {gauge_id}_king_tide_metrics.csv")
print(f"  - {gauge_id}_upcoming_king_tides.png / .csv")
print(f"  - {gauge_id}_gpd_fit.png")

print("\n" + "=" * 70)

"""
Jupyter-style script for King Tides and Extreme Value Analysis.

Set GAUGE_ID below, then run this script to:
1. Use the tide gauge set by GAUGE_ID (NOAA ID)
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

from TideGauge_helpers import (
    supplement_tide_gauge_data,
    upcoming_winter_year,
    load_tide_gauge_data,
    load_gauge_datum,
    load_gauge_coordinates,
    extract_predicted_tides,
    calculate_ntr,
)
from TideGaugeAnalysis_KingTidesExtreme import (
    KingTideDetector,
    ExtremeValueAnalyzer,
    plot_king_tide_levels,
    plot_king_tide_levels_stacked,
    king_tide_metrics,
    plot_king_tide_metric_boxplots,
    plot_king_tide_metric_timeseries,
    upcoming_king_tides,
    plot_upcoming_winter,
)
from STOFS_downloader import download_stofs_forecasts

# ===============================================================================
# CONFIGURATION
# ===============================================================================

# Output directory for all results
OUTPUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\Figures\KingTide"
)

# Tide gauge to analyze (key of GAUGES)
GAUGE_ID = "9449424"  # Cherry Point

# NOAA tide gauges (gauge_id: name)
# Coordinates will be loaded from metadata files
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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ===============================================================================
# STOFS FORECAST CONFIGURATION
# ===============================================================================

# Download STOFS forecasts? (SSCOFS and STOFS3D water level predictions)
DOWNLOAD_STOFS = True

# Output directory for forecast data (None uses NOAA default: D:\Data\WL_Forecast)
STOFS_OUTPUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\STOFS_Forecasts"
)

# STOFS forecast configuration
STOFS_DOWNLOAD_SSCOFS = True  # Strait of San Juan de Fuca model
STOFS_DOWNLOAD_STOFS3D = True  # STOFS-3D-Pacific model
STOFS_SOURCE = "station"  # "station" (small, recommended) or "mesh" (nearest node)
STOFS_VERIFY_SSL = False  # Set to True if behind firewall without SSL issues

# ===============================================================================
# STEP 1: SELECT TIDE GAUGE
# ===============================================================================

print("\n" + "=" * 70)
print("TIDE GAUGE ANALYSIS: KING TIDES & EXTREME VALUES")
print("=" * 70)

print("\nAvailable NOAA Tide Gauges:")
for gauge_id, name in GAUGES.items():
    print(f"  {gauge_id}: {name}")

gauge_id = GAUGE_ID

if gauge_id not in GAUGES:
    print(f"ERROR: Unknown gauge ID '{gauge_id}'")
    exit(1)

gauge_name = GAUGES[gauge_id]
print(f"\nSelected: {gauge_name} ({gauge_id})")

# Load gauge coordinates from metadata
gauge_coords = load_gauge_coordinates(gauge_id)
if gauge_coords:
    gauge_lat, gauge_lon = gauge_coords
    print(f"Coordinates: {gauge_lat:.4f}°N, {gauge_lon:.4f}°E")
else:
    print(f"ERROR: Could not load coordinates for gauge {gauge_id}")
    exit(1)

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
# STEP 2b: OPTIONAL - DOWNLOAD NOAA STOFS FORECASTS
# ===============================================================================

stofs_result = None
if DOWNLOAD_STOFS:
    print("\n" + "-" * 70)
    print("DOWNLOADING NOAA STOFS FORECASTS")
    print("-" * 70)
    
    try:
        stofs_result = download_stofs_forecasts(
            gauge_id=gauge_id,
            lat=gauge_lat,
            lon=gauge_lon,
            output_dir=STOFS_OUTPUT_DIR,
            download_sscofs=STOFS_DOWNLOAD_SSCOFS,
            download_stofs3d=STOFS_DOWNLOAD_STOFS3D,
            source=STOFS_SOURCE,
            verify_ssl=STOFS_VERIFY_SSL,
        )
        
        if stofs_result["sscofs"]:
            print(f"\n✓ SSCOFS forecast downloaded")
            print(f"  Location: {stofs_result['sscofs']['point']['point_name']}")
            print(f"  Forecast file: {stofs_result['sscofs']['combined_file']}")
        else:
            print(f"\n✗ SSCOFS forecast download failed")
        
        if stofs_result["stofs3d"]:
            print(f"\n✓ STOFS-3D-Pacific forecast downloaded")
            print(f"  Location: {stofs_result['stofs3d']['point']['point_name']}")
            print(f"  Forecast file: {stofs_result['stofs3d']['combined_file']}")
        else:
            print(f"\n✗ STOFS-3D-Pacific forecast download failed")
    
    except Exception as e:
        print(f"\n✗ Error downloading STOFS forecasts: {e}")
        logging.error(f"STOFS download error: {e}")
        stofs_result = None
else:
    print("\nSTOFS forecast download is disabled (DOWNLOAD_STOFS = False)")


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
        plot_king_tide_metric_boxplots(
            metrics[metrics["year"] < upcoming_year],
            datum,
            highlight=metrics[metrics["year"] == upcoming_year],
            highlight_label=f"Winter {upcoming_year}-{upcoming_year + 1}",
        ),
        "king_tide_metrics_boxplot",
    ),
    (
        plot_king_tide_metric_timeseries(metrics, datum, upcoming_year),
        "king_tide_metrics_timeseries",
    ),
    (
        plot_king_tide_levels_stacked(metrics, datum, upcoming_year),
        "king_tide_levels_stacked",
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
print(upcoming.round({c: 3 for c in upcoming.select_dtypes("number").columns}).to_string(index=False))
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
print(f"  Threshold: {analyzer.threshold:.3f} ft")
print(f"  Events per year: {analyzer.events_per_year:.2f} ({len(analyzer.events)} events)")
print("\nReturn Level Estimates (ft):")
print(analyzer.return_levels().round(3))

# Current winter (upcoming_year Oct - following Mar) maxima for the red dashed GPD lines
winter = water_levels.loc[
    pd.Timestamp(upcoming_year, 10, 1) : pd.Timestamp(upcoming_year + 1, 3, 31, 23, 59)
]
winter_label = f"Winter {upcoming_year}-{upcoming_year + 1}"

# Plot GPD
print("\nCreating GPD fit plot...")
fig = analyzer.plot_gpd_fit(
    metrics=metrics,
    metric_col="max_wl",
    current_max=winter["waterlevel"].max(),
    current_label=f"{winter_label} observed max",
)
output_file = OUTPUT_DIR / f"{gauge_id}_gpd_fit.png"
fig.savefig(output_file, dpi=150, bbox_inches="tight")
print(f"Saved: {output_file}")
plt.close(fig)

# Same analysis on predicted tides (observed period), with king tide max predicted tides
print("\nCreating predicted tide GPD fit plot...")
tide_series = water_levels.loc[wl_series.index, "predicted_wl"].dropna()
tide_analyzer = ExtremeValueAnalyzer(tide_series, datum=load_gauge_datum(gauge_id))
tide_analyzer.run()
print(f"  Tide threshold: {tide_analyzer.threshold:.3f} ft")
print(tide_analyzer.return_levels().round(3))
fig = tide_analyzer.plot_gpd_fit(
    metrics=metrics,
    metric_col="max_tide",
    ylabel=f"Predicted tide (ft {datum})" if datum else "Predicted tide (ft)",
    title="GPD Fit: Predicted Tidal Water Levels",
    current_max=winter["predicted_wl"].max(),
    current_label=f"{winter_label} predicted max",
)
output_file = OUTPUT_DIR / f"{gauge_id}_gpd_fit_tide.png"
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
print(f"  - {gauge_id}_king_tide_levels.png / _king_tide_levels_stacked.png")
print(f"  - {gauge_id}_king_tide_metrics_boxplot.png")
print(f"  - {gauge_id}_king_tide_metrics_timeseries.png")
print(f"  - {gauge_id}_king_tide_metrics.csv")
print(f"  - {gauge_id}_upcoming_king_tides.png / .csv")
print(f"  - {gauge_id}_gpd_fit.png / _gpd_fit_tide.png")

if DOWNLOAD_STOFS and stofs_result:
    print("\nDownloaded STOFS Forecasts:")
    if stofs_result["sscofs"]:
        print(f"  ✓ SSCOFS: {stofs_result['sscofs']['combined_file']}")
    if stofs_result["stofs3d"]:
        print(f"  ✓ STOFS-3D-Pacific: {stofs_result['stofs3d']['combined_file']}")

print("\n" + "=" * 70)

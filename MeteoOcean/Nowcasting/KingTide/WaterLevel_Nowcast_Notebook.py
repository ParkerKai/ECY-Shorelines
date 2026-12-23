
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
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for file output
import matplotlib.pyplot as plt
import logging

from TideGauge_helpers import (
    supplement_tide_gauge_data,
    upcoming_winter_year,
    load_tide_gauge_data,
    load_gauge_datum,
    load_gauge_datums,
    load_gauge_vdatums,
    datum_offset_m,
    load_gauge_coordinates,
    extract_predicted_tides,
    calculate_ntr,
)

from TideGaugeAnalysis_KingTidesExtreme import (
    KingTideDetector,
    ExtremeValueAnalyzer,
    plot_king_tide_levels,
    king_tide_metrics,
    _observed_period,
    plot_king_tide_metric_boxplots,
    plot_king_tide_metric_timeseries,
    upcoming_king_tides,
    plot_upcoming_winter,
)
from STOFS_downloader import download_stofs_forecasts, download_petss_forecast, estimate_model_offset_m
from NewcastPlottingFunctions import (
    plot_gpd_fit_with_forecast,
    plot_gpd_fit_three_panel,
    annual_maxima_july,
    plot_timeseries_3axis,
    plot_king_tide_metrics_boxplot_updated,
    plot_dual_violin_plots,
    plot_max_event_composition,
    extract_stofs_forecast_period,
    extract_both_stofs_forecasts,
)

def save_figure(fig, path, tries=5):
    """Save a figure, retrying because the OneDrive output folder intermittently raises OSError 22."""
    import time
    for attempt in range(tries):
        try:
            fig.savefig(str(path), dpi=150, bbox_inches="tight")
            return
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2)

# ===============================================================================
# CONFIGURATION
# ===============================================================================

# Output directory for all results
OUTPUT_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Projects\Nowcasting\Figures\Nowcast"
)

# Tide gauge to analyze (key of GAUGES)
GAUGE_ID = "9449424"  # 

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

# NOAA P-ETSS (probabilistic extra-tropical surge + tide, ~4 days, MLLW) with 10-90% ensemble range
DOWNLOAD_PETSS = True
PETSS_ENSEMBLE = "naefs"  # "naefs" (GEFS+CMC) or "gefs"

# ===============================================================================
# USER-SPECIFIED ANALYSIS PERIOD (For timeseries and boxplot analysis)
# ===============================================================================

# Define the period for detailed timeseries and boxplot analysis
# Format: YYYY-MM-DD
ANALYSIS_START_DATE = "2026-12-20"  # Start of analysis period
ANALYSIS_END_DATE = "2026-12-25"    # End of analysis period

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
gauge_datums = load_gauge_datums(gauge_id)
gauge_vdatums = load_gauge_vdatums(gauge_id)
logging.basicConfig(level=logging.INFO, format="%(message)s")
water_levels = supplement_tide_gauge_data(gauge_id, water_levels, datum)  # already in feet
M_TO_FT = 3.28084  # STOFS forecasts are in meters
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
            print(f"\n[OK] SSCOFS forecast downloaded")
            print(f"  Location: {stofs_result['sscofs']['point']['point_name']}")
            print(f"  Forecast file: {stofs_result['sscofs']['combined_file']}")
        else:
            print(f"\n[FAIL] SSCOFS forecast download failed")

        if stofs_result["stofs3d"]:
            print(f"\n[OK] STOFS-3D-Pacific forecast downloaded")
            print(f"  Location: {stofs_result['stofs3d']['point']['point_name']}")
            print(f"  Forecast file: {stofs_result['stofs3d']['combined_file']}")
        else:
            print(f"\n[FAIL] STOFS-3D-Pacific forecast download failed")

    except Exception as e:
        print(f"\n[FAIL] Error downloading STOFS forecasts: {e}")
        logging.error(f"STOFS download error: {e}")
        stofs_result = None
else:
    print("\nSTOFS forecast download is disabled (DOWNLOAD_STOFS = False)")

# ===============================================================================
# STEP 2c: OPTIONAL - DOWNLOAD NOAA P-ETSS FORECAST
# ===============================================================================

petss_result = None
petss_ft = None  # P-ETSS in feet (MLLW), columns incl. twl, twl_p10, twl_p90, surge, surge_p10, surge_p90
if DOWNLOAD_PETSS:
    print("\n" + "-" * 70)
    print("DOWNLOADING NOAA P-ETSS FORECAST")
    print("-" * 70)
    try:
        petss_result = download_petss_forecast(
            gauge_id=gauge_id,
            output_dir=STOFS_OUTPUT_DIR,
            ensemble=PETSS_ENSEMBLE,
            verify_ssl=STOFS_VERIFY_SSL,
        )
        petss_m = petss_result["data"].copy()
        # P-ETSS levels are MLLW; shift level columns (not surge/bias anomalies) to the gauge datum
        petss_shift_m, _petss_src = datum_offset_m(gauge_datums, "MLLW", datum, gauge_vdatums)
        level_cols = ["tide_m", "obs_m", "twl_m", "twl_p90_m", "twl_p10_m"]
        petss_m[level_cols] = petss_m[level_cols] + petss_shift_m
        petss_ft = (petss_m * M_TO_FT).rename(columns=lambda c: c.removesuffix("_m"))
        print(f"\n[OK] P-ETSS cycle {petss_result['cycle']:%Y-%m-%d %Hz}")
        print(f"  Datum: MLLW -> {datum} (shift {petss_shift_m:+.3f} m, {_petss_src})")
        print(f"  File: {petss_result['csv_file']}")
    except Exception as e:
        print(f"\n[FAIL] Error downloading P-ETSS forecast: {e}")
        logging.error(f"P-ETSS download error: {e}")
        petss_result = None
        petss_ft = None
else:
    print("\nP-ETSS forecast download is disabled (DOWNLOAD_PETSS = False)")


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
    print(f"[OK] Found predicted tides column")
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

# ===============================================================================
# STEP 4: KING TIDE METRICS (BOXPLOT AND ACROSS YEARS)
# ===============================================================================

print("\n" + "-" * 70)
print("KING TIDE METRICS")
print("-" * 70)

metrics = king_tide_metrics(king_tides, water_levels)
print(metrics.groupby("period")[["max_wl", "max_tide", "max_ntr"]].describe().T)
metrics.to_csv(OUTPUT_DIR / f"{gauge_id}_king_tide_metrics.csv", index=False)

# Parse user-specified period
analysis_start = pd.to_datetime(ANALYSIS_START_DATE)
analysis_end = pd.to_datetime(ANALYSIS_END_DATE)
print(f"\nAnalysis period: {analysis_start.date()} to {analysis_end.date()}")

# Find max water level in user-specified period
user_period_data = water_levels[
    (water_levels.index >= analysis_start) & 
    (water_levels.index <= analysis_end)
]
user_period_max_wl = user_period_data['waterlevel'].max()
print(f"Max water level in user period: {user_period_max_wl:.2f} ft")

# Note: Dual violin plot will be created after GPD analysis (which provides POT exceedances)

# ===============================================================================
# STEP 5: TIMESERIES ANALYSIS (3-AXIS: WATER LEVEL, TIDES, NTR)
# ===============================================================================

print("\n" + "-" * 70)
print("TIMESERIES ANALYSIS FOR USER-SPECIFIED PERIOD")
print("-" * 70)

# Extract both STOFS forecast models for the period if available
sscofs_wl = None
stofs3d_wl = None
if stofs_result:
    sscofs_wl, stofs3d_wl = extract_both_stofs_forecasts(stofs_result, analysis_start, analysis_end)
    # Forecasts are in meters; shift to the gauge datum, then convert to feet
    # STOFS-3D-Pac and SSCOFS are both treated as referenced to local mean sea level (MSL)
    obs_m = water_levels["waterlevel"] / M_TO_FT
    if stofs3d_wl is not None:
        stofs3d_shift_m, _ = datum_offset_m(gauge_datums, "MSL", datum, gauge_vdatums)
        _chk = estimate_model_offset_m(stofs_result["stofs3d"]["combined_file"], obs_m)
        print(f"STOFS-3D-Pac (MSL) -> {datum}: shift {stofs3d_shift_m:+.3f} m; "
              f"check vs gauge obs (before shift) {_chk['offset_m']:+.3f} m, r={_chk['corr']:.3f}")
        stofs3d_wl = (stofs3d_wl + stofs3d_shift_m) * M_TO_FT
    if sscofs_wl is not None:
        # SSCOFS agrees with gauge MSL to within a small bias (checked below), so treat it as MSL
        sscofs_shift_m, _src = datum_offset_m(gauge_datums, "MSL", datum, gauge_vdatums)
        _chk = estimate_model_offset_m(stofs_result["sscofs"]["combined_file"], obs_m)
        print(f"SSCOFS (MSL) -> {datum}: shift {sscofs_shift_m:+.3f} m ({_src}); "
              f"mean bias vs gauge obs (not removed) {_chk['offset_m']:+.3f} m, r={_chk['corr']:.3f}")
        sscofs_wl = (sscofs_wl + sscofs_shift_m) * M_TO_FT

# Create 3-axis timeseries plot with both forecasts
print("\nCreating 3-axis timeseries plot (Water Level, Tides, NTR)...")
fig = plot_timeseries_3axis(
    water_levels=water_levels,
    sscofs_water_level=sscofs_wl,
    stofs3d_water_level=stofs3d_wl,
    petss=petss_ft,
    datum=datum,
    start_date=analysis_start,
    end_date=analysis_end,
    title_suffix=f"({analysis_start.date()} to {analysis_end.date()})"
)
output_file = OUTPUT_DIR / f"{gauge_name}_Timeseries.png"
save_figure(fig, output_file)
print(f"Saved: {output_file}")
plt.close(fig)

# ===============================================================================
# STEP 6: EXTREME VALUE ANALYSIS (GPD)
# ===============================================================================

print("\n" + "-" * 70)
print("EXTREME VALUE ANALYSIS (GPD)")
print("-" * 70)

# Observed water levels only (predictions extend before the observed record)
wl_series = water_levels["waterlevel"].dropna()

print(
    f"\nRunning extreme value analysis on {len(wl_series)} water level observations..."
)
print(f"Data source: Observed water levels (column='waterlevel')")
print(f"Date range: {wl_series.index[0]} to {wl_series.index[-1]}")

# ForwardStop threshold selection, 72 h peaks declustering (POT_Extremes_XR)
print("Selecting POT threshold and fitting GPD (ForwardStop)...")
analyzer = ExtremeValueAnalyzer(wl_series, datum=load_gauge_datum(gauge_id))
analyzer.run()
print(f"  Threshold: {analyzer.threshold:.2f} ft")
print(
    f"  Events per year: {analyzer.events_per_year:.2f} ({len(analyzer.events)} events)"
)
print("\nReturn Level Estimates (ft):")
print(analyzer.return_levels().round(3))

# Calculate STOFS max water levels for comparison
sscofs_max_wl = None
stofs3d_max_wl = None
if sscofs_wl is not None:
    sscofs_max_wl = sscofs_wl.max()
    print(f"\nSSCOFS Forecast Max (user period): {sscofs_max_wl:.2f} ft")
if stofs3d_wl is not None:
    stofs3d_max_wl = stofs3d_wl.max()
    print(f"STOFS-3D Forecast Max (user period): {stofs3d_max_wl:.2f} ft")
petss_max_wl = None
if petss_ft is not None:
    _pw = petss_ft.loc[analysis_start:analysis_end, "twl"].dropna()
    if len(_pw) > 0:
        petss_max_wl = _pw.max()
        _p90 = petss_ft.loc[_pw.index, "twl_p90"].max()
        _p10 = petss_ft.loc[_pw.index, "twl_p10"].max()
        print(f"P-ETSS Forecast Max (user period): {petss_max_wl:.2f} ft "
              f"(10-90% ensemble range of max: {_p90:.2f} to {_p10:.2f} ft)")
print(f"Gauge Observed Max (user period): {user_period_max_wl:.2f} ft")

# Plot GPD with gauge max (red) and both forecast models as cross-hairs
print("\nCreating GPD fit plot with forecast comparison...")
fig = plot_gpd_fit_with_forecast(
    analyzer=analyzer,
    gauge_max_wl=user_period_max_wl,
    sscofs_max_wl=sscofs_max_wl,
    stofs3d_max_wl=stofs3d_max_wl,
    petss_max_wl=petss_max_wl,
    datum=datum
)
output_file = OUTPUT_DIR / f"{gauge_name}_GPD_Fit.png"
save_figure(fig, output_file)
print(f"Saved: {output_file}")
plt.close(fig)

# POT/GPD analysis for predicted tide and observed NTR (same method as water levels),
# restricted to the observed record so all three analyses cover the same period
print("\nRunning POT/GPD analysis on predicted tides and observed NTR...")
tide_series = water_levels.loc[wl_series.index, "predicted_wl"].dropna()
ntr_series = water_levels.loc[wl_series.index, "ntr"].dropna()
tide_analyzer = ExtremeValueAnalyzer(tide_series, datum=datum)
tide_analyzer.run()
ntr_analyzer = ExtremeValueAnalyzer(ntr_series)
ntr_analyzer.run()
for _name, _an in [("Tide", tide_analyzer), ("NTR", ntr_analyzer)]:
    print(f"\n{_name}: threshold {_an.threshold:.2f} ft, "
          f"{_an.events_per_year:.2f} events/yr ({len(_an.events)} events)")
    print(_an.return_levels().round(3))

user_period_max_tide = user_period_data["predicted_wl"].max()
user_period_max_ntr = user_period_data["ntr"].max()
print(f"\nGauge max (user period): WL {user_period_max_wl:.2f} ft, "
      f"tide {user_period_max_tide:.2f} ft, NTR {user_period_max_ntr:.2f} ft")

print("\nCreating 3-panel GPD return interval plot (water level, tide, NTR)...")
fig = plot_gpd_fit_three_panel([
    (analyzer, user_period_max_wl,
     f"Water level (ft {datum})" if datum else "Water level (ft)",
     "GPD Fit: Observed Water Level"),
    (tide_analyzer, user_period_max_tide,
     f"Predicted tide (ft {datum})" if datum else "Predicted tide (ft)",
     "GPD Fit: Predicted Tide"),
    (ntr_analyzer, user_period_max_ntr,
     "Non-tidal residual (ft)",
     "GPD Fit: Observed Non-Tidal Residual"),
])
output_file = OUTPUT_DIR / f"{gauge_name}_GPD_Fit_WL_Tide_NTR.png"
save_figure(fig, output_file)
print(f"Saved: {output_file}")
plt.close(fig)

# Create dual violin plot: King Tides + POT exceedances
print("\nCreating dual violin plot (King Tides + POT)...")
king_tides_maxima = metrics['max_wl'].dropna()
pot_exceedances = pd.Series(analyzer.events.values, name='pot_exceedances')
# July-June annual maxima of observed water level (years with <80% daily coverage dropped)
annual_max = annual_maxima_july(wl_series, min_coverage=0.8)
print(f"Annual maxima (July-June): {len(annual_max)} years")
# Highest water level across SSCOFS, STOFS-3D and P-ETSS within the analysis period
_fc_maxes = [s.max() for s in (sscofs_wl, stofs3d_wl) if s is not None and len(s.dropna()) > 0]
if petss_ft is not None:
    _pt = petss_ft.loc[(petss_ft.index >= analysis_start) & (petss_ft.index <= analysis_end), 'twl'].dropna()
    if len(_pt) > 0:
        _fc_maxes.append(_pt.max())
forecast_max_wl = max(_fc_maxes) if _fc_maxes else None
fig = plot_dual_violin_plots(
    king_tides_maxima=king_tides_maxima,
    pot_exceedances=pot_exceedances,
    user_period_max=user_period_max_wl,
    datum=datum,
    metric_name="Water Level",
    annual_maxima=annual_max,
    forecast_max=forecast_max_wl,
)
output_file = OUTPUT_DIR / f"{gauge_name}_Violin_KingTides_POT.png"
save_figure(fig, output_file)
print(f"Saved: {output_file}")
plt.close(fig)

# Stacked bar: tide + NTR at the period maximum vs. mean of all POT events
print("\nCreating tide/NTR composition plot...")
# Time of the observed max water level within every king tide period (all periods, all years)
king_tide_max_times = []
for _periods in king_tides.values():
    for _info in _periods.values():
        _p = _observed_period(water_levels, _info)["waterlevel"].dropna()
        if len(_p) > 0:
            king_tide_max_times.append(_p.idxmax())
print(f"King tide maxima found: {len(king_tide_max_times)}")
fig, t_max = plot_max_event_composition(
    water_levels=water_levels,
    pot_event_times=analyzer.events.index,
    start_date=analysis_start,
    end_date=analysis_end,
    datum=datum,
    king_tide_max_times=king_tide_max_times,
    annual_max_times=annual_max.index,
)
print(f"Time of period maximum: {t_max}")
output_file = OUTPUT_DIR / f"{gauge_name}_Tide_NTR_Composition.png"
save_figure(fig, output_file)
print(f"Saved: {output_file}")
plt.close(fig)

# ===============================================================================
# SUMMARY
# ===============================================================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print(f"\nConfiguration:")
print(f"  Gauge: {gauge_name} ({gauge_id})")
print(f"  Analysis Period: {ANALYSIS_START_DATE} to {ANALYSIS_END_DATE}")
print(f"  STOFS Forecast: {'Enabled' if DOWNLOAD_STOFS else 'Disabled'}")
print(f"\nAll outputs saved to: {OUTPUT_DIR}")
print("\nGenerated files:")
print(f"  - {gauge_name}_Timeseries.png (3-axis: water level, tides, NTR)")
print(f"  - {gauge_name}_GPD_Fit.png (with gauge max and STOFS max)")
print(f"  - {gauge_name}_GPD_Fit_WL_Tide_NTR.png (3-panel GPD: water level, tide, NTR with gauge max)")
print(f"  - {gauge_name}_Violin_KingTides_POT.png (side-by-side violin plots with user period line)")
print(f"  - {gauge_name}_Tide_NTR_Composition.png (stacked tide + NTR: period max vs. POT mean)")
print(f"  - {gauge_id}_king_tide_metrics.csv")

if DOWNLOAD_STOFS and stofs_result:
    print("\nDownloaded STOFS Forecasts:")
    if stofs_result["sscofs"]:
        print(f"  [OK] SSCOFS: {stofs_result['sscofs']['combined_file']}")
    if stofs_result["stofs3d"]:
        print(f"  [OK] STOFS-3D-Pacific: {stofs_result['stofs3d']['combined_file']}")
if petss_result:
    print(f"  [OK] P-ETSS ({PETSS_ENSEMBLE}): {petss_result['csv_file']}")

print("\n" + "=" * 70)

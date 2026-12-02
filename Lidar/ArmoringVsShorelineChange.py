"""Is shoreline modification (armoring) associated with erosion vs accretion?

Transect bases (from the TransectShorelineChangeContour.py workflow) sit on the
ConditionSurvey.shp shoreline, so each base is matched to its nearest survey
segment (within MATCH_TOL_M) and takes that segment's Modified flag. The
per-transect change rates (rates_<datum>.parquet) are then compared between
modified and unmodified shoreline with Mann-Whitney U and Welch's t-test, and
shown as two violin plots.

Outputs in OUT_DIR: armoring_rates.csv, armoring_violin.png, armoring_stats.csv
"""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
from scipy import stats

from TransectShorelineChange import (
    CROSSING_DATUM,
    KEYS,
    REGIONS,
    TIDAL_DATUM_LAYER,
    TRANSECT_ROOT,
)
from TransectShorelineChangeContour import OUT_ROOT, OUTPUT_CRS, shoreline_paths

SURVEY_SHP = r"N:\SEA\Kai\Data\Shorelines\ConditionSurvey.shp"
MODIFIED_FIELD = "Modified"
MATCH_TOL_M = 10.0
# Set True to drop transects whose 95% CI on the rate spans zero.
SIGNIFICANT_ONLY = False

OUT_DIR = OUT_ROOT / "armoring_analysis"
GROUPS = {0: "Not modified", 1: "Modified"}
COUNTIES = [
    "thurston",
    "jefferson",
    "king",
    "kitsap",
    "mason",
    "pierce",
    "skagit",
    "snohomish",
    "clallam",
    "whatcom",
    "island",
    "san_juan",
]


def load_survey():
    survey = gpd.read_file(SURVEY_SHP, columns=[MODIFIED_FIELD]).to_crs(OUTPUT_CRS)
    survey = survey[survey[MODIFIED_FIELD].isin(GROUPS)]
    survey["geometry"] = survey.geometry.force_2d()
    return survey[[MODIFIED_FIELD, "geometry"]]


def load_region(region, survey):
    rates_path = shoreline_paths(region)["rates"]
    if not rates_path.exists():
        print(f"  {region}: no rates file, skipped")
        return None
    rates = pd.read_parquet(rates_path)
    bases = pyogrio.read_dataframe(
        TRANSECT_ROOT / region / "transects.gpkg",
        layer=TIDAL_DATUM_LAYER,
        columns=KEYS,
    ).to_crs(OUTPUT_CRS)
    bases = bases.merge(rates, on=KEYS, how="inner")
    joined = gpd.sjoin_nearest(
        bases,
        survey,
        how="inner",
        max_distance=MATCH_TOL_M,
        distance_col="match_dist_m",
    )
    # Ties at segment joins can duplicate a base; keep the closest match.
    joined = joined.sort_values("match_dist_m").drop_duplicates(KEYS)
    joined["region"] = region
    print(f"  {region}: {len(bases)} bases, {len(joined)} matched")
    return pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))

################################### MAIN #############################################
survey = load_survey()
parts = [load_region(r, survey) for r in REGIONS]
df = pd.concat([p for p in parts if p is not None], ignore_index=True)
df = df.dropna(subset=["rate_m_yr"])
if SIGNIFICANT_ONLY:
    df = df[(df["ci95_lower_m_yr"] > 0) | (df["ci95_upper_m_yr"] < 0)]

OUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_DIR / "armoring_rates.csv", index=False)

# Compute stats for overall data for the stats file
data = {name: df.loc[df[MODIFIED_FIELD] == k, "rate_m_yr"].to_numpy()
        for k, name in GROUPS.items()}
a, b = data["Not modified"], data["Modified"]

mw = stats.mannwhitneyu(a, b, alternative="two-sided")
welch = stats.ttest_ind(a, b, equal_var=False)
rows = [
    {"test": "Mann-Whitney U", "statistic": mw.statistic, "p_value": mw.pvalue},
    {"test": "Welch t", "statistic": welch.statistic, "p_value": welch.pvalue},
]
summary = pd.DataFrame(rows)
summary["n_not_modified"] = len(a)
summary["n_modified"] = len(b)
summary["median_not_modified"] = np.median(a)
summary["median_modified"] = np.median(b)
summary["mean_not_modified"] = a.mean()
summary["mean_modified"] = b.mean()
summary.to_csv(OUT_DIR / "armoring_stats.csv", index=False)
print(summary.T)

# Create boxplot grouped by county
fig, ax = plt.subplots(figsize=(14, 6))

# Prepare data for each county
county_positions = []
county_data = []
county_labels = []
x_pos = 1
x_ticks = []
x_tick_labels = []

stats_rows = []

for county in COUNTIES:
    county_df = df[df["region"] == county]
    if len(county_df) == 0:
        continue
    
    # Get data for this county
    unarmored = county_df[county_df[MODIFIED_FIELD] == 0]["rate_m_yr"].to_numpy()
    armored = county_df[county_df[MODIFIED_FIELD] == 1]["rate_m_yr"].to_numpy()
    
    if len(unarmored) == 0 or len(armored) == 0:
        continue
    
    # Plot boxes for this county
    bp = ax.boxplot([unarmored, armored], positions=[x_pos, x_pos + 1], widths=0.6,
                     patch_artist=True, showfliers=False)
    
    # Color the boxes
    for patch, color in zip(bp["boxes"], ["tab:blue", "tab:red"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    # Perform statistical tests for this county
    mw_county = stats.mannwhitneyu(unarmored, armored, alternative="two-sided")
    welch_county = stats.ttest_ind(unarmored, armored, equal_var=False)
    
    # Add p-value text above the grouped boxes
    # Use the lower p-value for display
    p_val = min(mw_county.pvalue, welch_county.pvalue)
    y_max = max(unarmored.max(), armored.max())
    y_min = min(unarmored.min(), armored.min())
    y_range = y_max - y_min
    text_y = y_max + y_range * 0.1
    
    # Add p-value text, formatted nicely
    p_text = f"p={p_val:.3g}"
    ax.text((x_pos + x_pos + 1) / 2, text_y, p_text, ha="center", va="bottom", fontsize=9)
    
    # Record stats
    stats_rows.append({
        "county": county,
        "mann_whitney_u": mw_county.statistic,
        "mann_whitney_p": mw_county.pvalue,
        "welch_t": welch_county.statistic,
        "welch_p": welch_county.pvalue,
        "n_unarmored": len(unarmored),
        "n_armored": len(armored),
        "median_unarmored": np.median(unarmored),
        "median_armored": np.median(armored),
    })
    
    # Set up tick labels
    x_ticks.append((x_pos + x_pos + 1) / 2)
    x_tick_labels.append(county.replace("_", " ").title())
    
    # Move to next county position (with space between county groups)
    x_pos += 3

# Save per-county stats
if stats_rows:
    county_stats = pd.DataFrame(stats_rows)
    county_stats.to_csv(OUT_DIR / "armoring_stats_by_county.csv", index=False)
    print("\nPer-county statistics:")
    print(county_stats)

# Format the plot
ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.7)
ax.grid(True, axis="y", alpha=0.3, linestyle="--")
ax.set_xticks(x_ticks)
ax.set_xticklabels(x_tick_labels, rotation=45, ha="right")
ax.set_ylabel(f"Shoreline change rate, {CROSSING_DATUM} (m/yr)\n(+ accretion, - erosion)")
ax.set_title("Armoring Impact on Shoreline Change by County")

# Create custom legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="tab:blue", alpha=0.6, label="Not modified"),
                   Patch(facecolor="tab:red", alpha=0.6, label="Modified")]
ax.legend(handles=legend_elements, loc="upper left")

# Adjust y-axis to focus on data range with some padding
all_data = []
for county in COUNTIES:
    county_df = df[df["region"] == county]
    if len(county_df) > 0:
        unarmored = county_df[county_df[MODIFIED_FIELD] == 0]["rate_m_yr"].to_numpy()
        armored = county_df[county_df[MODIFIED_FIELD] == 1]["rate_m_yr"].to_numpy()
        if len(unarmored) > 0 and len(armored) > 0:
            all_data.extend(unarmored)
            all_data.extend(armored)

if all_data:
    all_data = np.array(all_data)
    # Remove extreme outliers for better scaling (use 1st/99th percentile as reference)
    p1, p99 = np.percentile(all_data, [1, 99])
    data_range = p99 - p1
    padding = data_range * 0.15
    ax.set_ylim(p1 - padding, p99 + padding)

fig.subplots_adjust(bottom=0.2)
fig.savefig(OUT_DIR / "armoring_violin.png", dpi=200)


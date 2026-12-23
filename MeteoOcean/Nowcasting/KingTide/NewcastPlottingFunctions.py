"""
New plotting functions for Nowcast analysis with user-specified time periods.

Functions:
- plot_gpd_fit_with_forecast(): GPD fit plot with gauge max (red) and STOFS max (green) dots
- plot_timeseries_3axis(): 3-axis timeseries (water level, tides, NTR) for user period
- plot_king_tide_metrics_boxplot_updated(): Boxplot of all king tides with max red dot for user period
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple
import xarray as xr


def plot_gpd_fit_with_forecast(
    analyzer,
    gauge_max_wl: float,
    sscofs_max_wl: Optional[float] = None,
    stofs3d_max_wl: Optional[float] = None,
    petss_max_wl: Optional[float] = None,
    datum: str = "",
) -> plt.Figure:
    """
    GPD fit plot with cross-hairs showing gauge and forecast maxima.
    Horizontal lines represent water level, vertical lines show return periods.
    
    Parameters
    ----------
    analyzer : ExtremeValueAnalyzer
        Fitted extreme value analyzer
    gauge_max_wl : float
        Maximum observed water level in period (ft)
    sscofs_max_wl : float, optional
        Maximum SSCOFS forecast water level in period (ft)
    stofs3d_max_wl : float, optional
        Maximum STOFS-3D forecast water level in period (ft)
    datum : str
        Vertical datum reference
    
    Returns
    -------
    plt.Figure
        Figure with GPD fit and annotated maxima with cross-hairs
    """
    fig, ax = plt.subplots(figsize=(11, 6.5))
    markers = [("Gauge", gauge_max_wl, "red"),
               ("SSCOFS", sscofs_max_wl, "green"),
               ("STOFS-3D", stofs3d_max_wl, "orange"),
               ("P-ETSS", petss_max_wl, "purple")]
    _draw_gpd_panel(
        ax, analyzer, markers,
        ylabel=f"Water level (ft {datum})" if datum else "Water level (ft)",
        title="GPD Fit: Extreme Water Levels with Forecast Comparison",
    )
    return fig


def plot_gpd_fit_three_panel(panels, figsize=(11, 17)) -> plt.Figure:
    """
    Stacked GPD return-interval panels (e.g. water level, tide, NTR), each showing
    the fitted GPD, empirical events, POT threshold and the gauge-max cross-hair.

    Parameters
    ----------
    panels : list of (analyzer, gauge_max, ylabel, title)
    """
    fig, axes = plt.subplots(len(panels), 1, figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (analyzer, gauge_max, ylabel, title) in zip(axes, panels):
        _draw_gpd_panel(ax, analyzer, [("Gauge", gauge_max, "red")], ylabel, title)
    # Shared x axis: use the widest left limit and label only the bottom panel
    axes[0].set_xlim(left=min(ax.get_xlim()[0] for ax in axes))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
        ax.set_xlabel("")
    fig.tight_layout()
    return fig


def _draw_gpd_panel(ax, analyzer, markers, ylabel: str, title: str) -> None:
    """Draw a GPD return-level curve with cross-hairs for each (name, value, color) marker."""
    full = pd.Series(analyzer.ds["return_level_gpd"].values[0], index=analyzer.rp_all)
    rp_smooth = analyzer.rp_dense
    rl = full.loc[rp_smooth].to_numpy()

    # Empirical return periods
    n_years = analyzer.events.size / analyzer.events_per_year
    rank = np.arange(1, analyzer.events.size + 1)
    emp_rp = (n_years + 0.12) / (rank - 0.44)

    # Fitted GPD - extend to lower return periods
    ax.semilogx(rp_smooth, rl, "b-", lw=2.5, label="Fitted GPD")
    
    # Empirical events
    ax.scatter(emp_rp, analyzer.events.values, s=30, color="gray", alpha=0.6,
               label="Empirical (declustered events)")
    
    # Threshold line
    ax.axhline(analyzer.threshold, color="k", ls=":", lw=1, label="POT threshold")
    
    # Helper function to calculate return period from water level (with extrapolation)
    def get_return_period(wl_value):
        """Interpolate or extrapolate return period from fitted curve for given water level."""
        if np.isnan(wl_value):
            return np.nan
        
        # Check if above fitted curve (more extreme than any fitted value)
        if wl_value > rl.max():
            # Extrapolate to higher return periods (above 100-year)
            idx_high = np.argmax(rl)
            if idx_high > 0:
                x1, y1 = rp_smooth[idx_high - 1], rl[idx_high - 1]
                x2, y2 = rp_smooth[idx_high], rl[idx_high]
                log_x1, log_x2 = np.log10(x1), np.log10(x2)
                slope = (y2 - y1) / (log_x2 - log_x1) if (log_x2 - log_x1) != 0 else 0
                if slope != 0:
                    log_rp = log_x2 + (wl_value - y2) / slope
                    return 10 ** log_rp
            return 100.0
        
        # Check if below minimum fitted value (extrapolate to low return periods)
        if wl_value < rl.min():
            # Find the two lowest fitted points (at shortest return periods)
            min_idx = np.argmin(rl)
            # Try to find another point for slope
            if min_idx > 0:
                x1, y1 = rp_smooth[min_idx - 1], rl[min_idx - 1]
            elif min_idx < len(rl) - 1:
                x1, y1 = rp_smooth[min_idx + 1], rl[min_idx + 1]
            else:
                return 0.1
            
            x2, y2 = rp_smooth[min_idx], rl[min_idx]
            
            log_x1, log_x2 = np.log10(x1), np.log10(x2)
            slope_dy_dlogx = (y2 - y1) / (log_x2 - log_x1) if (log_x2 - log_x1) != 0 else 0
            
            if slope_dy_dlogx != 0:
                # Extrapolate downward in log space
                log_rp = log_x2 + (wl_value - y2) / slope_dy_dlogx
                rp_extrap = 10 ** log_rp
                return max(rp_extrap, 0.01)  # Floor at 0.01 years
            
            return 0.1
        
        # Within fitted range - standard interpolation
        idx = np.argmin(np.abs(rl - wl_value))
        return rp_smooth[idx]
    
    markers = [(n, v, c, get_return_period(v)) for n, v, c in markers if v is not None]

    # Fix axis limits first so the guide lines can start at the axes edges
    all_y = np.concatenate([rl, analyzer.events.values, [analyzer.threshold], [m[1] for m in markers]])
    y_pad = 0.05 * (np.nanmax(all_y) - np.nanmin(all_y))
    x_left = min([0.5] + [0.8 * m[3] for m in markers if np.isfinite(m[3])])
    y_bottom = np.nanmin(all_y) - y_pad
    ax.set_xlim(left=x_left)
    ax.set_ylim(bottom=y_bottom, top=np.nanmax(all_y) + y_pad)

    # Guide lines run only from the axes (left / bottom) to the intersection point
    for name, wl, color, rp in markers:
        # Start far beyond the axes (clipped) so the lines reach the axes edges even when
        # shared x-limits are widened afterwards
        ax.hlines(wl, 1e-6, rp, color=color, ls="--", lw=1.5, alpha=0.7)
        ax.vlines(rp, -1e6, wl, color=color, ls="--", lw=1.5, alpha=0.7)
        ax.plot([], [], color=color, ls="--", lw=1.5,
                label=f"{name} Max: {wl:.2f} ft ({rp:.1f}-yr event)")

    ax.set_xlabel("Return period (years)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontweight="bold", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3, which="both")


def annual_maxima_july(wl: pd.Series, min_coverage: float = 0.8) -> pd.Series:
    """
    Annual maximum of an observed series on a July 1 - June 30 year.

    Years where fewer than `min_coverage` of the days have data are dropped.
    Returns the maxima indexed by the time each maximum occurred.
    """
    wl = wl.dropna()
    start_year = wl.index[0].year - 1 if wl.index[0].month < 7 else wl.index[0].year
    maxima = {}
    for yr in range(start_year, wl.index[-1].year + 1):
        t0, t1 = pd.Timestamp(yr, 7, 1), pd.Timestamp(yr + 1, 7, 1)
        seg = wl.loc[t0:t1 - pd.Timedelta(seconds=1)]
        if len(seg) == 0:
            continue
        if seg.index.normalize().nunique() / (t1 - t0).days < min_coverage:
            continue
        maxima[seg.idxmax()] = seg.max()
    return pd.Series(maxima, name="annual_max").sort_index()


def plot_max_event_composition(
    water_levels: pd.DataFrame,
    pot_event_times,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    datum: str = "",
    king_tide_max_times=None,
    annual_max_times=None,
) -> Tuple[plt.Figure, pd.Timestamp]:
    """
    Stacked bars of tide + NTR (feet): (0) at the time of the user-period maximum,
    (1) mean over the time of maximum of every king tide period (if provided),
    (2) mean over all POT events, (3) mean over the time of each July-July annual
    maximum (if provided). Whiskers are +/- 1 std across the sample.

    Returns
    -------
    (figure, time of the user-period maximum)
    """
    period = water_levels.loc[start_date:end_date]
    t_max = period["waterlevel"].idxmax()

    def stats(times):
        d = water_levels.reindex(pd.DatetimeIndex(times))[["predicted_wl", "ntr"]].dropna()
        return (d["predicted_wl"].mean(), d["ntr"].mean(),
                d["predicted_wl"].std(), d["ntr"].std(), len(d))

    bars = [("Period max\n" + f"{t_max:%Y-%m-%d %H:%M}",
             float(water_levels.loc[t_max, "predicted_wl"]),
             float(water_levels.loc[t_max, "ntr"]), None, None, "Period max")]
    if king_tide_max_times is not None and len(king_tide_max_times) > 0:
        tm, nm, ts, ns, n = stats(king_tide_max_times)
        bars.append((f"Mean of king tide\nmaxima (n={n})", tm, nm, ts, ns, "King tide mean"))
    tm, nm, ts, ns, n = stats(pot_event_times)
    bars.append((f"Mean of POT events\n(n={n})", tm, nm, ts, ns, "POT mean"))
    if annual_max_times is not None and len(annual_max_times) > 0:
        tm, nm, ts, ns, n = stats(annual_max_times)
        bars.append((f"Mean of annual\nmaxima (n={n})", tm, nm, ts, ns, "Annual max mean"))

    fig, ax = plt.subplots(figsize=(4 + 2.5 * len(bars), 6))
    x = np.arange(len(bars))
    tides = [b[1] for b in bars]
    ntrs = [b[2] for b in bars]
    ax.bar(x, tides, width=0.5, color="lightblue", edgecolor="k", linewidth=1, label="Tide (predicted)")
    ax.bar(x, ntrs, width=0.5, bottom=tides, color="mediumseagreen", edgecolor="k", linewidth=1,
           label="Non-tidal residual")

    # Whiskers (std across each sample) on the mean bars only; tide and NTR whiskers are
    # offset horizontally so they don't overlap when the NTR is small
    first = True
    whisker_handles = []
    for xi, (_, tide, ntr, tstd, nstd, _) in zip(x, bars):
        if tstd is None:
            continue
        # Black line drawn first and slightly thicker gives the whisker a thin black edge
        for dx, y0, err, color, lab in [(-0.05, tide, tstd, "lightblue", "Tide ±1 std"),
                                        (0.05, tide + ntr, nstd, "mediumseagreen", "NTR ±1 std")]:
            edge = ax.errorbar(xi + dx, y0, yerr=err, color="k", capsize=6, lw=3.5, capthick=3.5,
                               zorder=3)
            face = ax.errorbar(xi + dx, y0, yerr=err, color=color, capsize=6, lw=2, capthick=2,
                               zorder=4)
            if first:
                whisker_handles.append(((edge, face), lab))
        first = False

    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylabel(f"Water level (ft {datum})" if datum else "Water level (ft)", fontsize=11)
    ax.set_title("Tide and NTR Composition: Period Maximum vs. Extreme Event Samples",
                 fontweight="bold", fontsize=12)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.2)
    # Tuple handles overlay the black edge and grey face so legend whiskers match the plot
    handles, labels = ax.get_legend_handles_labels()
    handles += [h for h, _ in whisker_handles]
    labels += [lab for _, lab in whisker_handles]
    ax.legend(handles, labels, fontsize=9, loc="upper center", ncol=4)
    ax.grid(True, alpha=0.3, axis="y")

    lines = []
    for label, _, (_, tide, ntr, tstd, nstd, short) in [(b[0], b[1], b) for b in bars]:
        if tstd is None:
            lines.append(f"{short}: tide {tide:.2f} ft, NTR {ntr:.2f} ft")
        else:
            lines.append(f"{short}: tide {tide:.2f} ± {tstd:.2f} ft, NTR {ntr:.2f} ± {nstd:.2f} ft")
    ax.text(0.02, 0.03, "\n".join(lines), transform=ax.transAxes, fontsize=8, va="bottom",
            ha="left", bbox=dict(boxstyle="round", facecolor="lightgrey", alpha=0.95))
    return fig, t_max

def plot_timeseries_3axis(
    water_levels: pd.DataFrame,
    sscofs_water_level: Optional[pd.Series] = None,
    stofs3d_water_level: Optional[pd.Series] = None,
    petss: Optional[pd.DataFrame] = None,
    datum: str = "",
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """
    3-axis timeseries plot: water level, astronomical tides, and non-tidal residual.
    
    Parameters
    ----------
    water_levels : pd.DataFrame
        DataFrame with columns 'waterlevel', 'predicted_wl', 'ntr'
    sscofs_water_level : pd.Series, optional
        SSCOFS forecast water level to overlay
    stofs3d_water_level : pd.Series, optional
        STOFS-3D forecast water level to overlay
    petss : pd.DataFrame, optional
        P-ETSS forecast in feet with columns twl, twl_p10, twl_p90, surge, surge_p10, surge_p90
    datum : str
        Vertical datum reference
    start_date : pd.Timestamp, optional
        Start date for timeseries (defaults to data start)
    end_date : pd.Timestamp, optional
        End date for timeseries (defaults to data end)
    title_suffix : str
        Suffix for figure title
    
    Returns
    -------
    plt.Figure
        Figure with 3 subplots
    """
    # Subset to user-specified period
    if start_date is None:
        start_date = water_levels.index.min()
    if end_date is None:
        end_date = water_levels.index.max()
    
    mask = (water_levels.index >= start_date) & (water_levels.index <= end_date)
    subset = water_levels[mask].copy()
    
    # Also subset forecast data if provided
    sscofs_subset = None
    if sscofs_water_level is not None:
        sscofs_subset = sscofs_water_level[
            (sscofs_water_level.index >= start_date) & 
            (sscofs_water_level.index <= end_date)
        ].copy()
    
    stofs3d_subset = None
    if stofs3d_water_level is not None:
        stofs3d_subset = stofs3d_water_level[
            (stofs3d_water_level.index >= start_date) & 
            (stofs3d_water_level.index <= end_date)
        ].copy()
    
    petss_subset = None
    if petss is not None:
        petss_subset = petss[(petss.index >= start_date) & (petss.index <= end_date)]

    # Create figure with 3 subplots
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 1, figure=fig, hspace=0.2)
    
    # Axis 1: Water Level
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(subset.index, subset['waterlevel'], 'k-', lw=1.5, label='Observed', alpha=0.8)
    if sscofs_subset is not None:
        ax1.plot(sscofs_subset.index, sscofs_subset, 'r-', lw=1.5, label='SSCOFS Forecast', alpha=0.7)
    if stofs3d_subset is not None:
        ax1.plot(stofs3d_subset.index, stofs3d_subset, 'orange', lw=1.5, label='STOFS-3D Forecast', alpha=0.7)
    if petss_subset is not None:
        tw = petss_subset.dropna(subset=['twl'])
        ax1.fill_between(tw.index, tw['twl_p90'], tw['twl_p10'], color='purple', alpha=0.2,
                         label='P-ETSS 10-90% range')
        ax1.plot(tw.index, tw['twl'], 'purple', lw=1.5, label='P-ETSS Forecast', alpha=0.8)
    ax1.set_ylabel(f'Water Level (ft {datum})' if datum else 'Water Level (ft)', fontsize=10)
    ax1.set_title(f'Water Level Timeseries {title_suffix}', fontweight='bold', fontsize=11)
    ax1.legend(fontsize=9, loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    
    # Axis 2: Astronomical Tides
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(subset.index, subset['predicted_wl'], 'k-', lw=1.5, label='NOAA Predicted Tide')
    if petss_subset is not None and {'twl', 'surge'}.issubset(petss_subset.columns):
        # P-ETSS tide = total water level minus surge
        pt = (petss_subset['twl'] - petss_subset['surge']).dropna()
        ax2.plot(pt.index, pt, 'purple', lw=1.5, label='P-ETSS Tide', alpha=0.8)
    ax2.set_ylabel(f'Tide (ft {datum})' if datum else 'Tide (ft)', fontsize=10)
    ax2.set_title('Astronomical Tides', fontweight='bold', fontsize=11)
    ax2.legend(fontsize=9, loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    
    # Axis 3: Non-Tidal Residual (NTR)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.plot(subset.index, subset['ntr'], 'k-', lw=1.5, label='Observed NTR', alpha=0.8)
    
    # Calculate SSCOFS NTR if forecast available
    if sscofs_subset is not None and 'predicted_wl' in subset.columns:
        # Align SSCOFS and predictions for subtraction
        common_idx = sscofs_subset.index.intersection(subset.index)
        if len(common_idx) > 0:
            sscofs_ntr = sscofs_subset.loc[common_idx] - subset.loc[common_idx, 'predicted_wl']
            ax3.plot(common_idx, sscofs_ntr, 'r-', lw=1.5, label='SSCOFS NTR', alpha=0.7)
    
    # Calculate STOFS-3D NTR if forecast available
    if stofs3d_subset is not None and 'predicted_wl' in subset.columns:
        # Align STOFS-3D and predictions for subtraction
        common_idx = stofs3d_subset.index.intersection(subset.index)
        if len(common_idx) > 0:
            stofs3d_ntr = stofs3d_subset.loc[common_idx] - subset.loc[common_idx, 'predicted_wl']
            ax3.plot(common_idx, stofs3d_ntr, 'orange', lw=1.5, label='STOFS-3D NTR', alpha=0.7)
    
    if petss_subset is not None:
        sg = petss_subset.dropna(subset=['surge'])
        ax3.fill_between(sg.index, sg['surge_p90'], sg['surge_p10'], color='purple', alpha=0.2,
                         label='P-ETSS surge 10-90% range')
        ax3.plot(sg.index, sg['surge'], 'purple', lw=1.5, label='P-ETSS surge', alpha=0.8)

    ax3.axhline(0, color='k', ls='--', lw=0.5, alpha=0.5)
    ax3.set_xlabel('Date', fontsize=10)
    ax3.set_ylabel('NTR (ft)', fontsize=10)
    ax3.set_title('Non-Tidal Residual (Observed - Predicted Tide)', fontweight='bold', fontsize=11)
    ax3.legend(fontsize=9, loc='upper left')
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    # Upper panels share the bottom panel's x axis, so drop their tick labels
    ax1.tick_params(labelbottom=False)
    ax2.tick_params(labelbottom=False)
    
    return fig


def plot_king_tide_metrics_boxplot_updated(
    all_king_tides_data: pd.DataFrame,
    user_period_max: float,
    metric_col: str = 'max_wl',
    datum: str = "",
    metric_name: str = "Water Level",
) -> plt.Figure:
    """
    Boxplot of all king tide periods with single red dot for user-specified period max.
    
    Parameters
    ----------
    all_king_tides_data : pd.DataFrame
        DataFrame with king tide metrics for all periods/years
    user_period_max : float
        Maximum value for user-specified period (shown as red dot)
    metric_col : str
        Column name to plot ('max_wl', 'max_tide', or 'max_ntr')
    datum : str
        Vertical datum reference
    metric_name : str
        Display name for metric
    
    Returns
    -------
    plt.Figure
        Figure with boxplot and annotated user period
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Boxplot of all data
    bp = ax.boxplot(
        [all_king_tides_data[metric_col].dropna()],
        positions=[1],
        widths=0.6,
        patch_artist=True,
        showmeans=False,
        meanprops=dict(marker='D', markerfacecolor='red', markeredgecolor='red', markersize=8),
    )
    
    # Customize boxplot colors
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    for whisker in bp['whiskers']:
        whisker.set(lw=1.5, color='darkblue')
    
    for median in bp['medians']:
        median.set(lw=2, color='darkblue')
    
    # Red dot for user-specified period
    ax.scatter([1], [user_period_max], s=200, color='red', marker='o', 
               zorder=5, label=f'User Period Max: {user_period_max:.2f} ft', 
               edgecolors='darkred', linewidth=2)
    
    # Statistics
    stats = all_king_tides_data[metric_col].describe()
    
    ax.set_ylabel(f'{metric_name} (ft {datum})' if datum else f'{metric_name} (ft)', fontsize=11)
    ax.set_title(f'King Tide {metric_name} Distribution', fontweight='bold', fontsize=12)
    ax.set_xticks([1])
    ax.set_xticklabels(['All King Tides'])
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add text box with statistics
    stats_text = f"Mean: {stats['mean']:.2f} ft\nMedian: {stats['50%']:.2f} ft\nStd: {stats['std']:.2f} ft\nMin: {stats['min']:.2f} ft\nMax: {stats['max']:.2f} ft"
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    return fig


def plot_dual_violin_plots(
    king_tides_maxima: pd.Series,
    pot_exceedances: pd.Series,
    user_period_max: float,
    datum: str = "",
    metric_name: str = "Water Level",
    annual_maxima: Optional[pd.Series] = None,
    forecast_max: Optional[float] = None,
) -> plt.Figure:
    """
    Side-by-side violin plots for King Tides, POT exceedances and (optionally)
    July-July annual maxima with user period marker.
    
    Parameters
    ----------
    king_tides_maxima : pd.Series
        Maximum water levels for each king tide period
    pot_exceedances : pd.Series
        All POT (Peak Over Threshold) exceedances
    user_period_max : float
        Maximum value for user-specified period (shown as a dashed line)
    datum : str
        Vertical datum reference
    metric_name : str
        Display name for metric
    annual_maxima : pd.Series, optional
        Annual maximum for each July-June year
    forecast_max : float, optional
        Maximum across all forecast models         (shown as a purple line)
    
            Returns
            -------
            plt.Figure
                Figure with side-by-side violin plots and user period marker
    """
    fig, ax = plt.subplots(figsize=(10 if annual_maxima is None else 12, 6))
    
    # Prepare data for violin plot
    groups = [("King Tides", "King Tides", king_tides_maxima.dropna()),
              ("POT", "POT Exceedances", pot_exceedances.dropna())]
    if annual_maxima is not None:
        groups.append(("Annual Max", "Annual Maxima", annual_maxima.dropna()))
    data_to_plot = [g[2].values for g in groups]
    positions = list(range(1, len(groups) + 1))
    
    # Create violin plot (all data are used for the KDE; nothing is trimmed)
    parts = ax.violinplot(data_to_plot, positions=positions, widths=0.7, showmeans=True, showmedians=False)
    
    # Customize violin colors
    for pc in parts['bodies']:
        pc.set_facecolor('lightblue')
        pc.set_alpha(0.7)
        pc.set_edgecolor('darkblue')
    
    # Mean line matches the min/max whiskers
    parts['cmeans'].set_color('darkblue')
    parts['cmeans'].set_linewidth(2)
    parts['cmeans'].set_label('Mean')
    parts['cbars'].set_color('darkblue')
    parts['cmaxes'].set_color('darkblue')
    parts['cmins'].set_color('darkblue')
    
    # Dashed horizontal line for user-specified period max (across both violins)
    ax.axhline(user_period_max, color='k', ls='--', lw=2,
               label=f'User Period Max: {user_period_max:.2f} ft', zorder=5)
    if forecast_max is not None and np.isfinite(forecast_max):
        ax.axhline(forecast_max, color='purple', ls='--', lw=2,
                   label=f'Forecast Max: {forecast_max:.2f} ft', zorder=5)
    title_names = ", ".join(g[0] for g in groups)
    
    ax.set_ylabel(f'{metric_name} (ft {datum})' if datum else f'{metric_name} (ft)', fontsize=11)
    ax.set_title(f'{title_names} {metric_name} Distributions', fontweight='bold', fontsize=12)
    ax.set_xticks(positions)
    ax.set_xticklabels([f'{g[1]}\n(n={len(g[2])})' for g in groups])
    ax.legend(fontsize=10, loc='lower center')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add text box with statistics (outside the axes so it doesn't cover the violins)
    blocks = []
    for short, _, vals in groups:
        s = vals.describe()
        blocks.append(
            f"{short}:\n"
            f"  Mean: {s['mean']:.2f} ft\n"
            f"  Median: {s['50%']:.2f} ft\n"
            f"  Std: {s['std']:.2f} ft\n"
            f"  Max: {s['max']:.2f} ft"
        )
    stats_text = "\n\n".join(blocks)
    ax.text(1.01, 0.0, stats_text, transform=ax.transAxes, fontsize=8,
            verticalalignment='bottom', horizontalalignment='left', multialignment='left',
            bbox=dict(boxstyle='round', facecolor='lightgrey', alpha=0.9))
    
    return fig


def extract_stofs_forecast_period(
    stofs_file: Path,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> Optional[pd.Series]:
    """
    Extract water level from STOFS forecast for specified date range.
    
    Parameters
    ----------
    stofs_file : Path
        Path to STOFS combined NetCDF file
    start_date : pd.Timestamp
        Start date
    end_date : pd.Timestamp
        End date
    
    Returns
    -------
    pd.Series or None
        Water level time series from STOFS, or None if file not found
    """
    if not stofs_file.exists():
        return None
    
    try:
        ds = xr.open_dataset(stofs_file)
        
        # Convert time to datetime if needed
        times = pd.to_datetime(ds['time'].values)
        water_level = ds['water_level'].values
        
        # Create series
        wl_series = pd.Series(water_level, index=times)
        
        # Subset to requested period
        mask = (wl_series.index >= start_date) & (wl_series.index <= end_date)
        result = wl_series[mask].copy()
        
        ds.close()
        return result if len(result) > 0 else None
        
    except Exception as e:
        print(f"Error loading STOFS forecast: {e}")
        return None


def extract_both_stofs_forecasts(
    stofs_result: dict,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple:
    """
    Extract both SSCOFS and STOFS3D forecasts for specified date range.
    
    Parameters
    ----------
    stofs_result : dict
        Result dictionary from download_stofs_forecasts()
    start_date : pd.Timestamp
        Start date
    end_date : pd.Timestamp
        End date
    
    Returns
    -------
    tuple
        (sscofs_wl, stofs3d_wl) where each is pd.Series or None
    """
    sscofs_wl = None
    stofs3d_wl = None
    
    if stofs_result:
        # Try SSCOFS
        if stofs_result.get("sscofs"):
            sscofs_file = Path(stofs_result["sscofs"]["combined_file"])
            sscofs_wl = extract_stofs_forecast_period(sscofs_file, start_date, end_date)
            if sscofs_wl is not None:
                print(f"Loaded SSCOFS forecast ({len(sscofs_wl)} points)")
        
        # Try STOFS3D
        if stofs_result.get("stofs3d"):
            stofs3d_file = Path(stofs_result["stofs3d"]["combined_file"])
            stofs3d_wl = extract_stofs_forecast_period(stofs3d_file, start_date, end_date)
            if stofs3d_wl is not None:
                print(f"Loaded STOFS-3D-Pacific forecast ({len(stofs3d_wl)} points)")
    
    return sscofs_wl, stofs3d_wl

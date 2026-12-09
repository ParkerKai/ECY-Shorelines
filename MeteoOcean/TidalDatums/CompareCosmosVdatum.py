"""Compare CoSMoS-derived tidal datums with VDatum and NOAA gauge datums at transect bases.

Inputs
  * CoSMoS datums per county (CosmosTidalDatums.py -> parquet)
  * VDatum datums at transect bases (Lidar/TransectTidalDatums.py ->
    layer `transect_bases_tidal_datums` in each county's transects.gpkg)
  * NOAA published datums (datums_<name>_<id>.json) of tide gauges in the county

Method
  CoSMoS datums are assigned to every transect base from the nearest CoSMoS
  station. All datums are metres relative to NAVD88. Gauges whose NOAA datums
  lack a NAVD88 tie are compared relative to MSL only.

Outputs (OUT_DIR)
  * <county>_datum_comparison.gpkg      transect-base datums for both datasets
  * <county>_*.png                      per-county figures
  * summary_stats_by_county.csv, summary_all_counties.png
  * tide_gauge_datum_comparison.csv, tide_gauge_datum_comparison.png

Run from the `geoprocessing` conda environment (needs geopandas):
    python CompareCosmosVdatum.py [county ...]
"""

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

COSMOS_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\WLs\Cosmos_TidalDatums"
)
OUT_DIR = COSMOS_DIR / "Comparison"
TG_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies"
    r"\Documents\Data\TideGauge\Hourly"
)
COUNTY_ROOT = Path(r"N:\SEA\Kai\Data\BarriersToMigration\counties_v4")
TRANSECT_GPKG_NAME = "transects.gpkg"
VDATUM_LAYER = "transect_bases_tidal_datums"
KEYS = ["path_id", "sample_id"]

# county -> (name in transects folder, name in CoSMoS file names)
COUNTIES = {
    "clallam": "clallam", "island": "island", "jefferson": "jefferson",
    "king": "king", "kitsap": "kitsap", "mason": "mason", "pierce": "pierce",
    "san_juan": "sanjuan", "skagit": "skagit", "snohomish": "snohomish",
    "thurston": "thurston", "whatcom": "whatcom",
}

GAUGES = {  # county -> {station id: name}
    "clallam": { "9443090": "NeahBay", "9444090": "PortAngeles"},
    "jefferson": {"9444900": "PortTownsend"},
    "san_juan": {"9449880": "FridayHarbor"},
    "whatcom": {"9449424": "CherryPoint"},
    "king": {"9447130": "Seattle"},
    "kitsap": {"9445958": "Bremerton"},
    "pierce": {"9446484": "Tacoma"},
}

# Common datums: label -> (CoSMoS/NOAA key, VDatum key)
DATUMS = {
    "MHHW": ("MHHW", "MHHW"),
    "MHW": ("MHW", "MHW"),
    "MSL": ("MSL", "LMSL"),
    "MLW": ("MLW", "MLW"),
    "MLLW": ("MLLW", "MLLW"),
}
MAX_GAUGE_DIST_KM = 10.0  # skip gauges farther than this from the nearest transect base / CoSMoS station


def vd_col(key: str) -> str:
    return f"vdatum_{key}_m"


def cs_col(key: str) -> str:
    return f"cosmos_{key}_m"


def load_county(county: str) -> tuple[gpd.GeoDataFrame, pd.DataFrame] | None:
    pq = COSMOS_DIR / f"CosmosTidalDatums_{COUNTIES[county]}.parquet"
    gpkg = COUNTY_ROOT / county / TRANSECT_GPKG_NAME
    if not pq.exists() or not gpkg.exists():
        print(f"{county}: missing {pq if not pq.exists() else gpkg}, skipping")
        return None
    cosmos = pd.read_parquet(pq)
    cosmos = cosmos[(cosmos["status"] == "ok") & cosmos["MHHW"].notna()].reset_index(drop=True)
    bases = gpd.read_file(gpkg, layer=VDATUM_LAYER)
    return bases, cosmos


def assign_cosmos(bases: gpd.GeoDataFrame, cosmos: pd.DataFrame) -> gpd.GeoDataFrame:
    """Nearest-station assignment of CoSMoS datums to transect bases."""
    to_proj = Transformer.from_crs("EPSG:4326", bases.crs, always_xy=True)
    sx, sy = to_proj.transform(cosmos["lon"].to_numpy(), cosmos["lat"].to_numpy())
    dist, idx = cKDTree(np.c_[sx, sy]).query(np.c_[bases.geometry.x, bases.geometry.y])
    out = bases.copy()
    out["cosmos_station"] = cosmos["station"].to_numpy()[idx]
    out["cosmos_dist_m"] = dist
    for key in ["MHHW", "MHW", "DTL", "MTL", "MSL", "MLW", "MLLW", "GT", "MN"]:
        out[cs_col(key)] = cosmos[key].to_numpy()[idx]
    for label, (ck, vk) in DATUMS.items():
        out[f"diff_{label}_m"] = out[cs_col(ck)] - out[vd_col(vk)]
    out["vdatum_GT_m"] = out[vd_col("MHHW")] - out[vd_col("MLLW")]
    out["vdatum_MN_m"] = out[vd_col("MHW")] - out[vd_col("MLW")]
    out["diff_GT_m"] = out[cs_col("GT")] - out["vdatum_GT_m"]
    out["diff_MN_m"] = out[cs_col("MN")] - out["vdatum_MN_m"]
    return out


def vdatum_columns(bases: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Rename VDatum `<datum>_navd88_m` columns to vdatum_<datum>_m."""
    ren = {f"{k}_navd88_m": vd_col(k) for k in ["MLLW", "MLW", "LMSL", "MHW", "MHHW"]}
    return bases.rename(columns=ren)


def load_gauge(gid: str, name: str) -> dict:
    j = json.loads((TG_DIR / f"NOAA_TG_{gid}" / f"datums_{name}_{gid}.json").read_text())
    d = j["datums"]
    offset = d.get("NAVD88", {}).get("value_MSL")  # NAVD88 relative to MSL
    return {
        "name": name, "id": gid, "lat": j["Latitude"], "lon": j["Longitude"],
        "epoch": j.get("epoch"), "datums_msl": {k: v["value_MSL"] for k, v in d.items()},
        "navd88_msl": offset,
    }


def gauge_table(county: str, comp: gpd.GeoDataFrame, cosmos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    to_proj = Transformer.from_crs("EPSG:4326", comp.crs, always_xy=True)
    tree = cKDTree(np.c_[comp.geometry.x, comp.geometry.y])
    cs_to = to_proj.transform(cosmos["lon"].to_numpy(), cosmos["lat"].to_numpy())
    cs_tree = cKDTree(np.c_[cs_to[0], cs_to[1]])
    for gid, name in GAUGES.get(county, {}).items():
        g = load_gauge(gid, name)
        gx, gy = to_proj.transform(g["lon"], g["lat"])
        d_vd, i_vd = tree.query([gx, gy])
        d_cs, i_cs = cs_tree.query([gx, gy])
        if max(d_vd, d_cs) / 1000 > MAX_GAUGE_DIST_KM:
            print(f"  Skipping {name}: nearest data {d_vd/1000:.1f} km (VDatum) / {d_cs/1000:.1f} km (CoSMoS)")
            continue
        vd, cs = comp.iloc[i_vd], cosmos.iloc[i_cs]
        for label, (ck, vk) in DATUMS.items():
            noaa_msl = g["datums_msl"][ck]
            noaa_msl_rel = noaa_msl  # relative to MSL
            noaa_navd = noaa_msl - g["navd88_msl"] if g["navd88_msl"] is not None else np.nan
            vd_navd, cs_navd = vd[vd_col(vk)], cs[ck]
            rows.append({
                "county": county, "gauge_id": gid, "gauge": name, "epoch": g["epoch"],
                "datum": label,
                "noaa_navd88_m": noaa_navd, "vdatum_navd88_m": vd_navd, "cosmos_navd88_m": cs_navd,
                "vdatum_minus_noaa_m": vd_navd - noaa_navd,
                "cosmos_minus_noaa_m": cs_navd - noaa_navd,
                "cosmos_minus_vdatum_m": cs_navd - vd_navd,
                # MSL-relative values are independent of the (sometimes missing) NAVD88 tie
                "noaa_rel_msl_m": noaa_msl_rel,
                "vdatum_rel_msl_m": vd_navd - vd[vd_col("LMSL")],
                "cosmos_rel_msl_m": cs_navd - cs["MSL"],
                "vdatum_dist_km": d_vd / 1000, "cosmos_dist_km": d_cs / 1000,
                "navd88_tie_available": g["navd88_msl"] is not None,
            })
    return pd.DataFrame(rows)


def pdf_plot(ax, a, b, label_a, label_b, xlabel):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    pad = max(0.05, 0.1 * (hi - lo))
    x = np.linspace(lo - pad, hi + pad, 500)
    for v, lab, c in [(a, label_a, "tab:blue"), (b, label_b, "tab:orange")]:
        if v.std() > 1e-6 and len(v) > 5:
            ax.fill_between(x, gaussian_kde(v)(x), alpha=0.35, color=c, label=f"{lab} (mean {v.mean():.2f} m)")
        else:
            ax.axvline(v.mean(), color=c, label=f"{lab} (mean {v.mean():.2f} m)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability density")
    ax.legend()


def county_figures(county: str, comp: gpd.GeoDataFrame, gt: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    pdf_plot(ax, comp[cs_col("MHHW")].to_numpy(), comp[vd_col("MHHW")].to_numpy(),
             "CoSMoS", "VDatum", "MHHW (m NAVD88)")
    ax.set_title(f"{county}: MHHW at transect bases (n={len(comp):,})")
    # gt is empty (no columns) when the county has no gauges within range
    for _, r in (gt[gt["datum"] == "MHHW"] if not gt.empty else gt).iterrows():
        if np.isfinite(r["noaa_navd88_m"]):
            ax.axvline(r["noaa_navd88_m"], color="k", ls="--", lw=1)
            ax.text(r["noaa_navd88_m"], ax.get_ylim()[1] * 0.95, f" {r['gauge']} (NOAA)",
                    rotation=90, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{county}_MHHW_pdf.png", dpi=200)
    plt.close(fig)

    # Scatter, difference map, and difference distributions
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    x, y = comp[vd_col("MHHW")], comp[cs_col("MHHW")]
    axs[0].scatter(x, y, s=2, alpha=0.4)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    axs[0].plot(lim, lim, "k--", lw=1)
    axs[0].set_xlabel("VDatum MHHW (m NAVD88)")
    axs[0].set_ylabel("CoSMoS MHHW (m NAVD88)")
    axs[0].set_title("MHHW")
    axs[0].set_aspect("equal")

    d = comp["diff_MHHW_m"]
    vmax = max(0.05, np.nanpercentile(np.abs(d), 98))
    sc = axs[1].scatter(comp.geometry.x / 1000, comp.geometry.y / 1000, c=d, s=2, cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax)
    fig.colorbar(sc, ax=axs[1], label="CoSMoS - VDatum MHHW (m)")
    axs[1].set_aspect("equal")
    axs[1].set_xlabel("Easting (km)")
    axs[1].set_ylabel("Northing (km)")
    axs[1].set_title("MHHW difference at transect bases")

    labels = list(DATUMS) + ["MN"]  # MN = mean tidal range (MHW-MLW)
    axs[2].boxplot([comp[f"diff_{k}_m"].dropna() for k in labels],
                   tick_labels=[k if k != "MN" else "Mean range" for k in labels], showfliers=False)
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_ylabel("CoSMoS - VDatum (m)")
    axs[2].set_title("Datum differences")
    fig.suptitle(county)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{county}_MHHW_comparison.png", dpi=200)
    plt.close(fig)

    # Tidal range (MHHW-MLLW) distribution and maps
    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    pdf_plot(axs[0], comp[cs_col("GT")].to_numpy(), comp["vdatum_GT_m"].to_numpy(),
             "CoSMoS", "VDatum", "Great diurnal range MHHW-MLLW (m)")
    axs[0].set_title("Tidal range")
    rng = np.r_[comp[cs_col("GT")].to_numpy(), comp["vdatum_GT_m"].to_numpy()]
    vmin, vmax = np.nanmin(rng), np.nanmax(rng)  # shared colour scale for both maps
    for ax, col, name in [(axs[1], cs_col("GT"), "CoSMoS"), (axs[2], "vdatum_GT_m", "VDatum")]:
        sc = ax.scatter(comp.geometry.x / 1000, comp.geometry.y / 1000, c=comp[col], s=2,
                        cmap="viridis", vmin=vmin, vmax=vmax)
        fig.colorbar(sc, ax=ax, label="MHHW-MLLW (m)")
        ax.set_aspect("equal")
        ax.set_xlabel("Easting (km)")
        ax.set_ylabel("Northing (km)")
        ax.set_title(f"{name} tidal range at transect bases")
    fig.suptitle(county)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{county}_TidalRange.png", dpi=200)
    plt.close(fig)


def gauge_figure(gt: pd.DataFrame) -> None:
    gauges = gt["gauge"].unique()
    fig, axs = plt.subplots(2, 1, figsize=(max(8, 1.8 * len(gauges) + 4), 9))
    w = 0.27
    for ax, (suffix, title, ref) in zip(
        axs,
        [("navd88_m", "Error relative to NOAA (m, NAVD88)", "noaa_navd88_m"),
         ("rel_msl_m", "Error relative to NOAA (m, relative to MSL)", "noaa_rel_msl_m")],
    ):
        labels, vd_err, cs_err = [], [], []
        for g in gauges:
            for lab in DATUMS:
                r = gt[(gt["gauge"] == g) & (gt["datum"] == lab)].iloc[0]
                labels.append(f"{g}\n{lab}")
                vd_err.append(r[f"vdatum_{suffix}"] - r[ref])
                cs_err.append(r[f"cosmos_{suffix}"] - r[ref])
        x = np.arange(len(labels))
        ax.bar(x - w / 2, vd_err, w, label="VDatum - NOAA", color="tab:orange")
        ax.bar(x + w / 2, cs_err, w, label="CoSMoS - NOAA", color="tab:blue")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, labels, fontsize=6, rotation=90)
        ax.set_ylabel(title)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "tide_gauge_datum_comparison.png", dpi=200)
    plt.close(fig)


def summary_stats(county: str, comp: gpd.GeoDataFrame) -> list[dict]:
    rows = []
    for label in list(DATUMS) + ["GT", "MN"]:
        d = comp[f"diff_{label}_m"].dropna()
        rows.append({
            "county": county, "datum": label, "n": len(d), "mean_diff_m": d.mean(),
            "median_diff_m": d.median(), "std_diff_m": d.std(), "rmse_m": np.sqrt((d**2).mean()),
            "p5_m": d.quantile(0.05), "p95_m": d.quantile(0.95), "max_abs_m": d.abs().max(),
        })
    return rows


def summary_figure(all_comp: dict[str, gpd.GeoDataFrame]) -> None:
    counties = list(all_comp)
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, label in zip(axs, ["MHHW", "MLLW"]):
        ax.boxplot([all_comp[c][f"diff_{label}_m"].dropna() for c in counties],
                   tick_labels=counties, showfliers=False)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel(f"CoSMoS - VDatum {label} (m)")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "summary_all_counties.png", dpi=200)
    plt.close(fig)


def main() -> None:
    counties = sys.argv[1:] or list(COUNTIES)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats, gauge_rows, all_comp = [], [], {}
    for county in counties:
        loaded = load_county(county)
        if loaded is None:
            continue
        bases, cosmos = loaded
        print(f"{county}: {len(bases):,} transect bases, {len(cosmos)} CoSMoS stations")
        comp = assign_cosmos(vdatum_columns(bases), cosmos)
        comp = comp.dropna(subset=[cs_col("MHHW"), vd_col("MHHW")]).reset_index(drop=True)
        gt = gauge_table(county, comp, cosmos)
        if not gt.empty:
            gauge_rows.append(gt)
        county_figures(county, comp, gt)
        comp.to_file(OUT_DIR / f"{county}_datum_comparison.gpkg", layer="transect_bases_datums", driver="GPKG")
        stats += summary_stats(county, comp)
        all_comp[county] = comp
        print(f"{county}: mean MHHW diff (CoSMoS - VDatum) = {comp['diff_MHHW_m'].mean():+.3f} m")

    if not all_comp:
        raise SystemExit("Nothing processed.")
    pd.DataFrame(stats).to_csv(OUT_DIR / "summary_stats_by_county.csv", index=False)
    summary_figure(all_comp)
    if gauge_rows:
        gt = pd.concat(gauge_rows, ignore_index=True)
        gt.to_csv(OUT_DIR / "tide_gauge_datum_comparison.csv", index=False)
        gauge_figure(gt)
        print(gt[gt["datum"] == "MHHW"][["gauge", "noaa_navd88_m", "vdatum_navd88_m", "cosmos_navd88_m",
                                         "noaa_rel_msl_m", "vdatum_rel_msl_m", "cosmos_rel_msl_m"]].round(3).to_string())


if __name__ == "__main__":
    main()

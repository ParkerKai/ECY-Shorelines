"""Pull NOAA tidal datums at a single lat/lon using vyperdatum and plot them.

Elevations of every available tidal datum are computed relative to REFERENCE
(e.g. NAVD88 or MLLW) using the newest NOAA NWLDATUM grids in vyperdatum's
proj.db, printed in the terminal, and shown as a stacked vertical bar plot.

RUN IN TERMINAL, NOT IN AN INTERACTIVE KERNEL.
"""

import os
import re
from pathlib import Path

VYPER_GRIDS_DIR = Path(r"D:\Data\VLM\vyper_grids")
# vyperdatum reads VYPER_GRIDS at import time; PROJ_DATA must match before pyproj loads.
os.environ["VYPER_GRIDS"] = str(VYPER_GRIDS_DIR)
os.environ["PROJ_DATA"] = str(VYPER_GRIDS_DIR)

import pyproj

# Pin PROJ to the vyper grids alone (see BarriersToMigration/TransectTidalDatums.py).
pyproj.datadir.set_data_dir(str(VYPER_GRIDS_DIR))
if "NOAA" not in pyproj.database.get_authorities():
    raise RuntimeError(
        f"PROJ could not load the NOAA authority from {VYPER_GRIDS_DIR / 'proj.db'}. "
        "Check the file exists and is not locked by another process."
    )

import matplotlib.pyplot as plt
import numpy as np
from pyproj.database import query_crs_info
from pyproj.enums import PJType
from vyperdatum.transformer import Transformer

# vyperdatum enables PROJ CDN fetching, which fails here; use only the local grids.
pyproj.network.set_network_enabled(False)

# ---------------------------------------------------------------- user settings
LAT = 47.4033
LON = -123.1409  # NAD83(2011) / WGS84 decimal degrees

REFERENCE = "NAVD88"  # "NAVD88" or any entry of TIDAL_DATUMS (e.g. "MLLW")
UNITS = "ft"  # "m" or "ft"
# Sensor elevation in UNITS relative to REFERENCE; None keeps elevations relative to REFERENCE.
# If set, all datums are expressed relative to the sensor (sensor = 0).
SENSOR_HEIGHT = 17.260
SAVE_DIR = Path(
    r"C:\Users\kaip461\OneDrive - Washington State Executive Branch Agencies\Documents\Data"
)
# ---------------------------------------------------------------------------

GEOG_CRS = "EPSG:6318"  # NAD83(2011) geographic
NAVD88_VCRS = "EPSG:5703"
TIDAL_DATUMS = ["MLLW", "MLW", "MTL", "DTL", "LMSL", "MSL", "MHW", "MHHW"]
M_TO_FT = 1.0 / 0.3048
UNIT_FACTOR = {"m": 1.0, "ft": M_TO_FT}


def find_datum_crs_codes() -> dict[str, list[str]]:
    """Map each tidal datum to NOAA vertical CRS codes from the newest NWL datum release."""
    infos = query_crs_info(auth_name="NOAA", pj_types=PJType.VERTICAL_CRS)
    candidates: dict[str, list] = {d: [] for d in TIDAL_DATUMS}
    for info in infos:
        name = info.name.upper()
        if "(FT)" in name:  # foot-unit CRSs have no transformation to meters
            continue
        for datum in TIDAL_DATUMS:
            if re.search(rf"\b{datum}\b", name):
                candidates[datum].append((info, name))

    def release(name: str) -> tuple[int, ...]:
        m = re.search(r"NWLDATUM_(\d+)\.(\d+)\.(\d+)", name)
        return tuple(int(g) for g in m.groups()) if m else (0, 0, 0)

    codes = {}
    for datum, matches in candidates.items():
        if not matches:
            continue
        newest = max(release(m[1]) for m in matches)
        matches = [m for m in matches if release(m[1]) == newest]
        # Prefer height (up) CRSs over depth variants.
        matches.sort(key=lambda m: ("DEPTH" in m[1], m[0].code))
        codes[datum] = [f"{m[0].auth_name}:{m[0].code}" for m in matches]
        print(f"{datum}: NWL datum release {'.'.join(map(str, newest))}")
    return codes


def vcrs_z(vcrs_from: str, vcrs_to: str) -> float:
    """Elevation (m) of the z=0 surface of vcrs_from relative to vcrs_to at the point."""
    try:
        tf = Transformer(
            crs_from=f"{GEOG_CRS}+{vcrs_from}", crs_to=f"{GEOG_CRS}+{vcrs_to}"
        )
        success, _, _, z = tf.transform_points(
            x=np.array([LON]), y=np.array([LAT]), z=np.zeros(1), always_xy=True
        )
    except Exception:
        return np.nan
    if not success or z is None or not np.isfinite(z[0]):
        return np.nan
    return float(z[0])


def best_value(codes: list[str], vcrs_to: str) -> float:
    for code in codes:
        z = vcrs_z(code, vcrs_to)
        if np.isfinite(z):
            return z
    return np.nan


def main() -> None:
    if UNITS not in UNIT_FACTOR:
        raise SystemExit(f"UNITS must be one of {list(UNIT_FACTOR)}")
    ref = REFERENCE.upper()
    if ref != "NAVD88" and ref not in TIDAL_DATUMS:
        raise SystemExit(f"REFERENCE must be NAVD88 or one of {TIDAL_DATUMS}")

    codes = find_datum_crs_codes()
    codes["NAVD88"] = [NAVD88_VCRS]
    if ref not in codes:
        raise SystemExit(f"No NOAA vertical CRS found for reference {ref}")

    # Datum elevation relative to the reference = datum -> reference transform of z=0.
    # Transform each datum to NAVD88 first, then subtract the reference's own value
    # so every datum shares the same (grid-covered) path.
    to_navd = {d: best_value(c, NAVD88_VCRS) for d, c in codes.items() if d != "NAVD88"}
    to_navd["NAVD88"] = 0.0
    ref_val = to_navd[ref]
    if not np.isfinite(ref_val):
        raise SystemExit(
            f"Reference {ref} has no grid coverage at ({LAT}, {LON}); cannot compute datums."
        )

    f = UNIT_FACTOR[UNITS]
    offset = SENSOR_HEIGHT or 0.0
    rel_label = "sensor" if SENSOR_HEIGHT is not None else ref
    elev = {d: (v - ref_val) * f - offset for d, v in to_navd.items()}
    missing = [d for d, v in elev.items() if not np.isfinite(v)]
    valid = {d: v for d, v in elev.items() if np.isfinite(v)}

    print(f"\nTidal datums at lat={LAT}, lon={LON}")
    if SENSOR_HEIGHT is not None:
        print(f"Elevations in {UNITS} relative to sensor ({SENSOR_HEIGHT} {UNITS} above {ref})")
    else:
        print(f"Elevations in {UNITS} relative to {ref}")
    print("-" * 36)
    for d, v in sorted(valid.items(), key=lambda kv: kv[1], reverse=True):
        print(f"{d:<8}{v:>10.3f} {UNITS}")
    if missing:
        print(f"\nNo grid coverage at this point for: {', '.join(missing)}")
    if len(valid) < 2:
        raise SystemExit("Not enough datums available to plot.")

    # Stacked bar: each datum's segment spans from the datum below it up to itself.
    ordered = sorted(valid.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(5, 8))
    cmap = plt.get_cmap("viridis")
    bottoms = [v for _, v in ordered[:-1]]
    heights = [ordered[i + 1][1] - ordered[i][1] for i in range(len(ordered) - 1)]
    colors = [cmap(i / max(len(heights) - 1, 1)) for i in range(len(heights))]
    ax.bar(0, heights, bottom=bottoms, width=0.5, color=colors, edgecolor="k")

    span = ordered[-1][1] - ordered[0][1]
    # Spread labels vertically so close datums (e.g. NAVD88/MLW) don't overlap.
    min_gap = 0.045 * span
    label_y = [v for _, v in ordered]
    for i in range(1, len(label_y)):
        label_y[i] = max(label_y[i], label_y[i - 1] + min_gap)
    shift = (label_y[-1] - ordered[-1][1]) / 2
    label_y = [y - shift for y in label_y]
    for (name, v), y in zip(ordered, label_y):
        ax.hlines(v, -0.25, 0.25, color="k", lw=1.5)
        ax.plot([0.25, 0.3], [v, y], color="k", lw=0.8)
        ax.text(0.32, y, f"{name}: {v:.2f} {UNITS}", va="center", ha="left", fontsize=10)
    ax.set_xlim(-0.5, 1.4)
    ax.set_ylim(ordered[0][1] - 0.05 * span, ordered[-1][1] + 0.05 * span)
    ax.set_xticks([])
    ax.set_ylabel(f"Elevation ({UNITS}, relative to {rel_label})")
    ax.set_title(f"Tidal datums\nlat {LAT}, lon {LON}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    out = SAVE_DIR / f"TidalDatums_{LAT}_{LON}_{UNITS}_{rel_label}.png"
    fig.savefig(out, dpi=200)
    print(f"Saved figure to {out}")
    plt.show()


if __name__ == "__main__":
    main()

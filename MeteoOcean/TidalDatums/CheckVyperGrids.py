"""Report which Washington VDatum grids are available/used by the vyperdatum PROJ setup.

Checks (1) grid files on disk, (2) grid names registered in proj.db, and
(3) the grid files PROJ actually selects for each tidal datum -> NAVD88 at test points.
"""

import os
import re
import sqlite3
from pathlib import Path

VYPER_GRIDS_DIR = Path(r"D:\Data\VLM\vyper_grids")
os.environ["VYPER_GRIDS"] = str(VYPER_GRIDS_DIR)
os.environ["PROJ_DATA"] = str(VYPER_GRIDS_DIR)

import pyproj

pyproj.datadir.set_data_dir(str(VYPER_GRIDS_DIR))
pyproj.network.set_network_enabled(False)

# (lon, lat) test points: south Puget Sound, north Puget Sound, Strait of Juan de Fuca.
TEST_POINTS = {
    "south_puget": (-122.90, 47.05),
    "north_puget": (-122.50, 48.20),
    "juan_de_fuca": (-123.50, 48.15),
}
DATUMS = ["MLLW", "MLW", "MTL", "DTL", "LMSL", "MHW", "MHHW"]


def files_on_disk() -> None:
    print("== WA grid files on disk ==")
    for p in sorted(VYPER_GRIDS_DIR.glob("*.tif")):
        if "(WA" in p.name:
            print(f"  {p.name}")
    print("  Names embed '<region>_vdatum_<version>_<yyyymmdd>'; look for 2025 dates.")


def proj_db_grids() -> None:
    print("\n== WA grid names registered in proj.db (grid_transformation) ==")
    con = sqlite3.connect(VYPER_GRIDS_DIR / "proj.db")
    rows = con.execute(
        "SELECT DISTINCT grid_name FROM grid_transformation ORDER BY grid_name"
    ).fetchall()
    con.close()
    wa = [r[0] for r in rows if r[0] and "(WA" in r[0]]
    for name in wa:
        print(f"  {name}")
    if not wa:
        print("  none found")
    years = sorted({m.group(1)[:4] for n in wa if (m := re.search(r"_(\d{8})_", n))})
    print(f"  Grid date years present: {years}")


def grids_used() -> None:
    print("\n== Grid files PROJ selects for datum -> NAVD88 ==")
    from pyproj.database import query_crs_info
    from pyproj.enums import PJType

    infos = query_crs_info(auth_name="NOAA", pj_types=PJType.VERTICAL_CRS)
    for datum in DATUMS:
        codes = [
            f"NOAA:{i.code}"
            for i in infos
            if "(FT)" not in i.name.upper()
            and "DEPTH" not in i.name.upper()
            and re.search(rf"\b{datum}\b", i.name.upper())
        ]
        for code in codes:
            try:
                tf = pyproj.Transformer.from_crs(
                    f"EPSG:6318+{code}", "EPSG:6318+EPSG:5703", always_xy=True
                )
            except Exception as exc:
                print(f"  {datum} {code}: could not build ({exc})")
                continue
            grids = sorted(set(re.findall(r"[^\s,=]+\.(?:tif|gtx)", tf.definition)))
            for label, (lon, lat) in TEST_POINTS.items():
                z = tf.transform(lon, lat, 0.0)[2]
                print(f"  {datum} {code} {label}: z={z:.3f} grids={grids}")


if __name__ == "__main__":
    files_on_disk()
    proj_db_grids()
    grids_used()

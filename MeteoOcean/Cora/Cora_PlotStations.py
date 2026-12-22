"""Plot CORA stations over the depth contour (helper for Cora_GenerateStations.py).

Runs in the `geoprocessing` env because matplotlib is unstable in CloudProcess.
    python Cora_PlotStations.py   (edit STATIONS_GPKG under __main__)
"""

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STATIONS_GPKG = r"D:\Data\CORA\CoraStations_OuterCoast\CoraStations_20m_1km.gpkg"


def plot_stations(gpkg):
    gpkg = Path(gpkg)
    stations = gpd.read_file(gpkg, layer="stations")
    contour = gpd.read_file(gpkg, layer="contour")
    cand = gpd.read_file(gpkg, layer="candidates")
    depth, spacing = stations.target_depth_m.iloc[0], stations.spacing_km.iloc[0]

    fig, ax = plt.subplots(figsize=(7, 10))
    ax.scatter(cand.geometry.x, cand.geometry.y, s=2, c="lightgray", label="candidate CORA nodes")
    for k, g in enumerate(contour.geometry):
        for part in getattr(g, "geoms", [g]):
            cx, cy = part.xy
            ax.plot(cx, cy, color="tab:blue", lw=1, label=f"{depth:g} m contour" if k == 0 else None)
    ax.scatter(stations.lon, stations.lat, s=18, c="tab:red", zorder=3, label=f"stations ({len(stations)})")
    for _, r in stations.iloc[::5].iterrows():
        ax.annotate(r.station_id[-3:], (r.lon, r.lat), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect(1 / np.cos(np.deg2rad(47.3)))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"CORA stations: {depth:g} m depth, ~{spacing:g} km spacing")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(gpkg.with_suffix(".png"), dpi=200)
    print(f"Wrote {gpkg.with_suffix('.png')}")


if __name__ == "__main__":
    plot_stations(STATIONS_GPKG)

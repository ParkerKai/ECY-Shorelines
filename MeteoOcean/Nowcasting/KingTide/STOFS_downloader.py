"""
Download and cache NOAA STOFS forecasts (SSCOFS and STOFS3D) for a tide gauge location.

Usage:
    from STOFS_downloader import download_stofs_forecasts
    
    result = download_stofs_forecasts(
        gauge_id="9449424",
        lat=48.317,
        lon=-123.133,
        output_dir=Path(...),
        download_sscofs=True,
        download_stofs3d=True,
        verify_ssl=False
    )
    
    # result contains paths to downloaded NetCDF files and metadata
"""

import sys
import logging
from datetime import datetime
from pathlib import Path

sys.path.insert(0, r"C:\Users\kaip461\GitHub\Kai_Python\DataDownload\NOAA_Forecast")

from Download_SSCOFS import download_sscofs_point
from Download_STOFS3D_Pac import download_stofs3d_pac_point


def download_stofs_forecasts(
    gauge_id: str,
    lat: float,
    lon: float,
    output_dir: Path | None = None,
    download_sscofs: bool = True,
    download_stofs3d: bool = True,
    source: str = "station",
    verify_ssl: bool = False,
) -> dict:
    """
    Download NOAA STOFS forecasts for a tide gauge location.
    
    Parameters
    ----------
    gauge_id : str
        NOAA tide gauge ID (e.g., "9449424" for Cherry Point).
    lat : float
        Latitude of the gauge (or location of interest).
    lon : float
        Longitude of the gauge (or location of interest).
    output_dir : Path, optional
        Root directory for forecast data. Defaults to D:\\Data\\WL_Forecast.
    download_sscofs : bool
        Whether to download SSCOFS (Strait of San Juan de Fuca) forecast.
    download_stofs3d : bool
        Whether to download STOFS-3D-Pacific forecast.
    source : str
        "station" (small, recommended) or "mesh" (nearest node, large reads).
    verify_ssl : bool
        Whether to verify SSL certificates (False for firewall testing).
    
    Returns
    -------
    dict
        Dictionary with keys "sscofs" and "stofs3d", each containing:
            - "cycle_file": Path to per-cycle NetCDF
            - "combined_file": Path to merged historical NetCDF
            - "cycle": datetime of the forecast cycle
            - "point": dict with model point metadata
        Missing datasets have None values.
    """
    if output_dir is None:
        from forecast_utils import DEFAULT_OUTPUT_ROOT
        output_dir = DEFAULT_OUTPUT_ROOT
    
    output_dir = Path(output_dir)
    location_name = f"TideGauge_{gauge_id}"
    
    result = {"sscofs": None, "stofs3d": None, "gauge_id": gauge_id, "timestamp": datetime.utcnow()}
    
    try:
        if download_sscofs:
            logging.info(f"Downloading SSCOFS forecast for gauge {gauge_id}...")
            sscofs_result = download_sscofs_point(
                lat, lon,
                name=location_name,
                source=source,
                output_root=output_dir,
                overwrite=False,
                verify_ssl=verify_ssl
            )
            result["sscofs"] = sscofs_result
            logging.info(f"✓ SSCOFS downloaded to {sscofs_result['combined_file']}")
    except Exception as e:
        logging.error(f"Failed to download SSCOFS: {e}")
        result["sscofs"] = None
    
    try:
        if download_stofs3d:
            logging.info(f"Downloading STOFS-3D-Pacific forecast for gauge {gauge_id}...")
            stofs3d_result = download_stofs3d_pac_point(
                lat, lon,
                name=location_name,
                source=source,
                output_root=output_dir,
                overwrite=False,
                verify_ssl=verify_ssl
            )
            result["stofs3d"] = stofs3d_result
            logging.info(f"✓ STOFS-3D-Pac downloaded to {stofs3d_result['combined_file']}")
    except Exception as e:
        logging.error(f"Failed to download STOFS-3D-Pacific: {e}")
        result["stofs3d"] = None
    
    return result


def load_stofs_forecast(forecast_file: Path):
    """
    Load STOFS forecast data from NetCDF file.
    
    Parameters
    ----------
    forecast_file : Path
        Path to combined NetCDF forecast file.
    
    Returns
    -------
    xarray.Dataset
        Dataset with water_level and is_forecast variables.
    """
    import xarray as xr
    return xr.open_dataset(forecast_file)

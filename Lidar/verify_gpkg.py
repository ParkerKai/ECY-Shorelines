"""
Quick verification script - run this to confirm all layers are accessible
Usage: python verify_gpkg.py <path_to_geopackage>
"""

import sys
from pathlib import Path

if len(sys.argv) > 1:
    gpkg_path = Path(sys.argv[1])
else:
    # Default to clallam region
    gpkg_path = Path(r'D:\Data\Lidar_CoastalChange\ShorelineChange_contour\clallam\erosion_hazard_zone.gpkg')

if not gpkg_path.exists():
    print(f"ERROR: File not found: {gpkg_path}")
    sys.exit(1)

try:
    import pyogrio
except ImportError:
    print("ERROR: pyogrio not installed. Install with: pip install pyogrio")
    sys.exit(1)

print(f"\nVerifying GeoPackage: {gpkg_path.name}\n")

try:
    layers_raw = pyogrio.list_layers(str(gpkg_path))
    layers = [layer[0] for layer in layers_raw]
    
    print(f"Found {len(layers)} layers:")
    for i, layer in enumerate(layers, 1):
        gdf = pyogrio.read_dataframe(str(gpkg_path), layer=layer)
        print(f"  {i:2d}. [{layer:25s}] {len(gdf):6d} features")
    
    # Verify expected layers
    expected_layers = {
        'shoreline_current', 'qa_points',
        'shoreline_30yr', 'zone_30yr', 'shoreline_30yr_sm', 'zone_30yr_sm',
        'shoreline_70yr', 'zone_70yr', 'shoreline_70yr_sm', 'zone_70yr_sm'
    }
    
    actual_layers = set(layers)
    missing = expected_layers - actual_layers
    extra = actual_layers - expected_layers
    
    if missing:
        print(f"\nWARNING: Missing expected layers: {missing}")
    if extra:
        print(f"\nWARNING: Unexpected extra layers: {extra}")
    
    if not missing and not extra:
        print("\nStatus: OK - All expected layers present and accessible!")
        print("You should now be able to open this file in ArcGIS and see all layers.")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

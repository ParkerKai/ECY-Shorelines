# ErosionHazardZone_Buffer.py Configuration Guide

## Quick Edit Locations

All configuration parameters are at the **top of ErosionHazardZone_Buffer.py** in the `CONFIGURATION` section (lines 50-85).

### Processing Control

**Run all regions (default):**
```python
REGIONS_TO_PROCESS = REGIONS
```

**Run specific region:**
```python
REGIONS_TO_PROCESS = ["san_juan"]  # or ["thurston"], ["olympic"], etc.
```

**Run multiple regions:**
```python
REGIONS_TO_PROCESS = ["san_juan", "thurston", "olympic"]
```

### Buffer Method

**Smoothing method (affects projected shoreline smoothness):**
```python
POINT_BUFFER_METHOD = "spline"           # Smooth curves (default, recommended)
# or:
POINT_BUFFER_METHOD = "savitzky_golay"   # Sharp features preserved
```

### Rate Smoothing

**Alongshore rate smoothing window (meters):**
```python
SMOOTH_SIGMA_M = 8.0  # Default - smooth over ±8m along shore
                      # Increase (10, 12) for more smoothing
                      # Decrease (5, 6) for preserving detail
```

**Smooth truncation distance:**
```python
SMOOTH_TRUNCATE = 3.0  # Default - standard Gaussian smoothing
                       # Rarely needs adjustment
```

### Segmentation

**Shoreline segment length (meters):**
```python
SEGMENT_LENGTH_M = 1.0  # Default - 1m segments
                        # Increase (2.0, 5.0) for faster processing
                        # Decrease (0.5) for finer resolution
```

### Output Filtering

**Minimum shoreline length to output (meters):**
```python
MIN_LINE_LEN_M = 10.0  # Fragments shorter than this are filtered
```

**Minimum zone area to output (square meters):**
```python
MIN_ZONE_AREA_M2 = 5.0  # Zones smaller than this are filtered
```

### Outlier Detection (Hampel Filter)

**Hampel filter half-window (meters along shore):**
```python
HAMPEL_HALF_M = 3 * SMOOTH_SIGMA_M  # Usually 24m with defaults
```

**Hampel filter outlier threshold:**
```python
HAMPEL_K = 3.0  # Standard (3.0 = 3 × median absolute deviation)
                # Increase (4.0, 5.0) to be less aggressive
                # Decrease (2.0) to remove more outliers
```

### Time Horizons

**Years to project (normally don't change):**
```python
HORIZONS_YR = [30, 70]  # 30-year and 70-year projections
```

---

## Common Tuning Scenarios

### Scenario 1: Too Much Detail (Spiky Curves)
**Problem:** Projected shorelines have sharp spikes and irregular curves

**Solution:**
```python
SMOOTH_SIGMA_M = 10.0  # Increase from 8.0
POINT_BUFFER_METHOD = "spline"
```

### Scenario 2: Too Much Smoothing (Lost Features)
**Problem:** Projected shorelines are over-smoothed, missing important features

**Solution:**
```python
SMOOTH_SIGMA_M = 6.0   # Decrease from 8.0
POINT_BUFFER_METHOD = "savitzky_golay"
```

### Scenario 3: Too Slow (Performance)
**Problem:** Processing takes too long

**Solution:**
```python
SEGMENT_LENGTH_M = 2.0  # Use 2m segments instead of 1m
                        # Reduces segments by ~50%, speeds up processing
```

### Scenario 4: Noisy Rates (Outliers)
**Problem:** Retreat rates have sudden jumps and dips

**Solution:**
```python
HAMPEL_K = 2.0  # More aggressive outlier removal
SMOOTH_SIGMA_M = 10.0  # Increase smoothing window
```

---

## Running the Script

### Single Region Test
```bash
# Edit CONFIGURATION to:
REGIONS_TO_PROCESS = ["san_juan"]

# Then run:
python ErosionHazardZone_Buffer.py
```

### Full Dataset
```bash
# Edit CONFIGURATION to:
REGIONS_TO_PROCESS = REGIONS

# Then run:
python ErosionHazardZone_Buffer.py
```

### Quick Validation
Just set one region and run - will show:
- Number of segments created
- Number of intersections loaded
- Raw and smoothed statistics
- Processing time
- Output file location

---

## Understanding Output Files

Output in: `D:\Data\Lidar_CoastalChange\ShorelineChange_contour\<region>\erosion_hazard_zone.gpkg`

**Layers created:**
- `shoreline_current` - Today's shoreline
- `shoreline_segments` - Segments with rates and retreat values
- `shoreline_30yr` - Projected shoreline 30 years (raw rates)
- `shoreline_30yr_sm` - Projected shoreline 30 years (smoothed rates)
- `zone_30yr` - Erosion hazard zone 30 years (raw rates)
- `zone_30yr_sm` - Erosion hazard zone 30 years (smoothed rates)
- `shoreline_70yr`, `shoreline_70yr_sm` - 70-year versions
- `zone_70yr`, `zone_70yr_sm` - 70-year versions
- `qa_points` - Transect intersection points with rates and retreat

---

## Default Configuration
```python
OUT_NAME = "erosion_hazard_zone.gpkg"
HORIZONS_YR = [30, 70]
VARIANTS = {"": "rate_m_yr", "_sm": "rate_smooth_m_yr"}

SEGMENT_LENGTH_M = 1.0
SMOOTH_SIGMA_M = 8.0
SMOOTH_TRUNCATE = 3.0

CI_FLOOR_M_YR = 0.025
HAMPEL_HALF_M = 3 * SMOOTH_SIGMA_M  # = 24m
HAMPEL_K = 3.0
MAD_FLOOR_M_YR = 0.01

MIN_LINE_LEN_M = 10.0
MIN_ZONE_AREA_M2 = 5.0
PIECE_CLIP_M = 10.0

POINT_BUFFER_METHOD = "spline"
REGIONS_TO_PROCESS = REGIONS
```

---

## Command Line No Longer Available
The refactored version uses scripted configuration only. If you need command-line options, edit this file and add command-line parsing to the `if __name__ == "__main__":` section.

---

## Questions?
See refactoring_summary.md for complete details on refactoring changes.

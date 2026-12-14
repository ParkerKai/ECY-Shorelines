# CoraMap_Plot.py - Quick Reference Guide

## Running the Script

### Basic Usage
```bash
# Simply run the script
python CoraMap_Plot.py
```

---

## Changing the Region

Edit line 37 in [CoraMap_Plot.py](file:///C:/Users/kaip461/github/ECY-Shorelines/MeteoOcean/Cora/CoraMap_Plot.py):

```python
# Select region: "Washington", "OuterCoast", or "PugetSound"
REGION = "Washington"  # <-- Change this
```

**Available options:**
- `"Washington"` - Full domain (default)
- `"OuterCoast"` - Pacific-facing coastline only
- `"PugetSound"` - Sheltered inland waters only

### Examples

**Generate Outer Coast maps:**
```python
REGION = "OuterCoast"
```
Then run: `python CoraMap_Plot.py`

**Generate Puget Sound maps:**
```python
REGION = "PugetSound"
```
Then run: `python CoraMap_Plot.py`

---

## Region Specifications

### Washington (Full Domain)
- **Latitude**: 46.0 to 49.2°N
- **Longitude**: -125.0 to -122.0°W
- **Coverage**: Entire outer coast and Puget Sound
- **Use case**: Overview of entire study area
- **Output names**: 
  - `CoraMap_MeanWaves_Washington.{png,pdf}`
  - `CoraMap_Hs50_Washington.{png,pdf}`

### Outer Coast
- **Latitude**: 46.0 to 48.5°N
- **Longitude**: -125.0 to -123.5°W
- **Coverage**: Pacific-facing coastline
- **Use case**: Focus on open ocean wave characteristics
- **Output names**: 
  - `CoraMap_MeanWaves_OuterCoast.{png,pdf}`
  - `CoraMap_Hs50_OuterCoast.{png,pdf}`

### Puget Sound
- **Latitude**: 47.0 to 49.2°N
- **Longitude**: -123.5 to -122.0°W
- **Coverage**: Sheltered inland waters
- **Use case**: Detailed look at smaller waves in Puget Sound
- **Output names**: 
  - `CoraMap_MeanWaves_PugetSound.{png,pdf}`
  - `CoraMap_Hs50_PugetSound.{png,pdf}`

---

## Output Figures

### CoraMap_MeanWaves_{region}
Three-panel figure showing:
1. **Left Panel**: Mean Significant Wave Height (Hs)
   - Displays spatial variation in average wave size
   - Color scale: 0.0 to 0.85 m (outer coast), smaller for Puget Sound
   - Automatically scaled to region's data range

2. **Middle Panel**: Mean Peak Wave Period (Tp)
   - Displays average dominant wave period
   - Color scale: 0.2 to 1.0 s
   - Longer periods on outer coast

3. **Right Panel**: Mean Wave Direction
   - Displays direction waves are traveling TOWARD
   - Color scale: 0-360° from north
   - Black arrows show direction of travel (toward)
   - Automatically spaced for region

### CoraMap_Hs50_{region}
Full-detail single-panel map showing:
- **50-year return level of Significant Wave Height**
- Extreme wave height expected in 50-year period
- Includes:
  - Shaded relief terrain
  - Compass rose
  - Scale bar
  - Inset map showing region location
  - City labels (only if in region)

---

## Wave Direction Convention

**Important**: Direction now indicates waves traveling **TOWARD** (not FROM)
- **0°** = Waves traveling TOWARD north
- **90°** = Waves traveling TOWARD east
- **180°** = Waves traveling TOWARD south
- **270°** = Waves traveling TOWARD west

Arrow direction and color bar both follow this convention.

---

## Color Scales

Color scales are automatically adjusted to match the data range in each region:

### Hs_mean (Significant Wave Height)
- **Washington**: 0.0 to 0.85 m (full range)
- **OuterCoast**: Varies (usually larger)
- **PugetSound**: Varies (usually smaller, sheltered)

This automatic scaling ensures optimal contrast for each region.

### Tp_mean (Peak Period)
- Consistent across regions: 0.2 to 1.0 s

### Dir_mean (Direction)
- Consistent across regions: 0-360°

### Hs50 (Return Level)
- Varies by region based on data

---

## Troubleshooting

### "Invalid region"
Make sure you use correct spelling (case-sensitive):
- ✓ `"Washington"`, `"OuterCoast"`, `"PugetSound"` (correct)
- ✗ `"washington"`, `"outer_coast"`, `"puget sound"` (incorrect)

### Expected files
Before running, ensure you have:
- `D:\CoraMap\CoraMap_Stats.nc` - Statistics file from CoraMap_Process.py
- Working GMT/PyGMT installation
- Sufficient disk space for temporary grids

### Output location
All figures saved to: `D:\CoraMap\Figures\`
(Directory created automatically if it doesn't exist)

---

## Performance Notes

Processing time depends on region size:
- **Washington**: ~2-3 minutes (full domain, more data)
- **OuterCoast**: ~1-2 minutes
- **PugetSound**: ~1-2 minutes

Smaller regions process faster due to less data being gridded.

---

## Related Scripts

- **CoraMap_Process.py** - Generates the statistics file (CoraMap_Stats.nc)
  Produces circular mean directions in "FROM" convention
  This script inverts to "TOWARD" convention for plotting

---

## Citation/Credit

All figures include data attribution:
"Data: NOAA CORA (NODD) SWAN waves on the native unstructured mesh, thinned to ~0.01° and gridded to 0.005°. Direction indicates waves traveling toward (circular mean)."


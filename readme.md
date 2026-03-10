![Drainage Plan](output/BANNER.png)

A Python-based geospatial analysis system for designing climate-adapted festival infrastructure to handle extreme rainfall events, reduce environmental damage, and improve site safety.

## Problem Statement

Increasingly severe rainfall events pose serious operational challenges for large outdoor festivals:

- Standing water, mud, and localised flooding
- Damage to ground surfaces and infrastructure
- Excess load on drainage and sewage systems
- Disruption to on-site operations and guest movement

## Solution Overview

The system provides an end-to-end analysis and optimisation pipeline covering five core areas:

**Terrain Analysis** — High-resolution DEM processing for slope, aspect, flow direction, flow accumulation, and Topographic Wetness Index (TWI).

**Soil Assessment** — Integration of GEUS Jordartskort geological data to map infiltration rates and mud susceptibility across festival zones.

**Rain Simulation** — Multi-scenario rainfall-runoff modelling with flood depth and duration tracking across five return periods.

**Risk Mapping** — Combined flood and mud risk indices weighted by zone priority.

**Drainage Optimisation** — Automated identification of optimal locations for drainage ditches, interception ditches, retention basins, and drain inlets, with optional budget-constrained selection.

## Project Structure

```
roskilde_climate_solution/
├── config/
│   ├── settings.py           # Configuration, paths, soil properties
│   └── costs.py              # Infrastructure cost parameters
├── src/
│   ├── data_loader.py        # Geospatial data loading
│   ├── terrain_analysis.py   # DEM derivatives and hydrology
│   ├── rain_simulation.py    # Rainfall-runoff simulation
│   ├── drainage_optimizer.py # Infrastructure optimisation
│   ├── budget_optimizer.py   # Budget-constrained optimisation
│   ├── budget_visualization.py
│   └── visualization.py      # Maps and reports
├── output/
├── main.py
├── budget_analysis.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Set Up a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate       # Linux/Mac
venv\Scripts\activate          # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Data Paths

Edit `config/settings.py` to point to your local data:

```python
DATA_ROOT = Path(r"C:\Users\YourUser\RoskildeData")

@dataclass
class DataPaths:
    dtm_folder: Path = DATA_ROOT / "DTM_616_69_TIF_UTM32-ETRS89"
    pointcloud_folder: Path = DATA_ROOT / "PUNKTSKY_616_69_TIF_UTM32-ETRS89"
    geodanmark_gpkg: Path = DATA_ROOT / "geodanmark_263528.gpkg"
    soil_shapefile_folder: Path = DATA_ROOT / "QGIS_Jord"
    festival_layout: Path = DATA_ROOT / "roskilde_layout_2026.geojson"
```

## Required Input Data

| Dataset | Format | Description |
|---------|--------|-------------|
| DTM (Digital Terrain Model) | GeoTIFF (.tif) | 0.4 m resolution elevation tiles |
| Point Cloud | LAZ (.laz) | LiDAR 3D point data (optional) |
| GeoDanmark | GeoPackage (.gpkg) | Infrastructure reference data |
| GEUS Jordartskort | Shapefile (.shp) | Soil and geology polygons |
| Festival Layout | GeoJSON | Zone boundaries with attributes |

### Festival Layout GeoJSON Format

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "name": "Orange Stage",
        "zone_type": "main_stage"
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[...], [...]]]
      }
    }
  ]
}
```

Supported `zone_type` values and their priority weighting:

| Zone Type | Priority |
|-----------|----------|
| `main_stage` | Highest |
| `stage` | High |
| `food_court` | High |
| `camping` | Medium-high |
| `tent` | Medium-high |
| `pathway` | Medium |
| `service` | Medium |
| `parking` | Lower |
| `storage` | Lower |

## Usage

### Full Analysis

```bash
python main.py
```

With a custom output directory:

```bash
python main.py --output ./my_results
```

Debug mode:

```bash
python main.py --debug
```

### Budget-Constrained Optimisation

The budget allocator selects infrastructure features within a defined spend limit using a greedy optimisation algorithm calibrated to Danish construction costs.

```bash
# Run with a 5 million DKK budget
python budget_analysis.py --budget 5000000

# Compare multiple budget levels
python budget_analysis.py --compare

# Show the cost structure
python budget_analysis.py --costs
```

#### Cost Structure (configurable in `config/costs.py`)

| Infrastructure Type | Fixed Cost | Variable Cost |
|---------------------|------------|---------------|
| Retention Basin | 50,000 DKK | 800 DKK/m² |
| Drainage Ditch | — | 350 DKK/m |
| Interception Ditch | — | 250 DKK/m |
| Drain Point | 15,000 DKK | — |

An overhead multiplier of 1.30× is applied, covering mobilisation (5%), contingency (15%), and engineering (10%).

#### Example Budget Comparison Output

```
BUDGET COMPARISON ANALYSIS
================================================================================
Budget          Features   Basins   Ditches    Intercept   Flood Red.  Mud Red.
--------------------------------------------------------------------------------
1.0M DKK        45         1        35         9           12.5%       8.2%
3.0M DKK        125        4        95         26          28.3%       18.1%
5.0M DKK        198        7        152        39          38.7%       24.2%
10.0M DKK       312        10       245        57          47.0%       28.0%
================================================================================
```

#### Programmatic Usage

```python
from src.budget_optimizer import BudgetOptimizer
from config.costs import InfrastructureCosts

costs = InfrastructureCosts(
    retention_basin_per_m2=900.0,
    drainage_ditch_per_m=400.0,
)

optimizer = BudgetOptimizer(costs=costs)
candidates = optimizer.generate_candidates(
    elevation, slope, flow_acc, flood_risk, mud_risk,
    transform, festival_zones
)

result = optimizer.optimize(budget=5_000_000)
print(result.summary())

gdf = result.to_geodataframe()
gdf.to_file("drainage_5M.geojson", driver="GeoJSON")
```

### Programmatic Usage (Full Pipeline)

```python
from main import RoskildeClimateAnalysis

analysis = RoskildeClimateAnalysis(output_dir=Path("./output"))
results = analysis.run_full_analysis()

print(f"Status: {results['status']}")
print(f"Outputs: {results['outputs']}")
print(f"Statistics: {results['statistics']}")
```

## Rain Scenarios

Five intensity scenarios are simulated, each running for 4 hours at 5-minute time steps:

| Scenario | Intensity (mm/hr) | Return Period | Description |
|----------|-------------------|---------------|-------------|
| Light | 2.5 | ~6 months | Typical light rain |
| Moderate | 7.5 | ~1 year | Moderate steady rain |
| Heavy | 15.0 | ~5 years | Heavy rainfall event |
| Extreme | 30.0 | ~10 years | Cloudburst (skybrud) |
| Catastrophic | 50.0 | ~50 years | Extreme event |

## Output Files

| File | Description |
|------|-------------|
| `terrain_overview.png` | Elevation, slope, and flow accumulation maps |
| `risk_maps_extreme.png` | Flood and mud risk visualisation |
| `drainage_plan.png` | Proposed infrastructure overlay |
| `scenario_comparison.png` | Risk comparison across all scenarios |
| `zone_risk_summary.png` | Per-zone risk bar chart |
| `drainage_plan.geojson` | Exportable drainage features (vector) |
| `flood_risk.tif` | Flood risk raster (GeoTIFF) |
| `mud_risk.tif` | Mud risk raster (GeoTIFF) |
| `climate_risk_report.html` | Full HTML report |
| `analysis_summary.json` | Machine-readable results |

## Sample Outputs

**Terrain overview** — elevation, slope, and flow accumulation derived from the 0.4 m DEM:

![Terrain Overview](output/terrain_overview.png)

**Rain scenario comparison** — flood risk across the five simulated return periods:

![Scenario Comparison](output/scenario_comparison.png)

**Zone risk map** — per-zone flood and mud risk classification across the 40 festival zones:

![Zone Risk Map](output/zone_risk_map.png)

**Proposed drainage plan** — optimised placement of retention basins, drainage ditches, and interception ditches:

![Drainage Plan](output/drainage_plan.png)

**Before/after comparison** — projected risk reduction following infrastructure implementation:

![Before After Comparison](output/before_after_comparison.png)

## Key Algorithms

**Flow Direction (D8)** — Each raster cell drains to its steepest downslope neighbour among the 8 surrounding cells.

**Flow Accumulation** — Counts the number of upstream cells draining through each point, identifying natural drainage pathways.

**Topographic Wetness Index (TWI)**

```
TWI = ln(a / tan(β))
```

Where `a` is the specific catchment area and `β` is local slope. Higher TWI values indicate wetter, more flood-prone conditions.

**Soil Infiltration** — Derived from GEUS legend codes:

- High infiltration (0.7–0.9): Sand, gravel
- Medium (0.3–0.7): Mixed sediments
- Low (0.05–0.3): Clay, silt

**Risk Calculation**

```
Flood Risk = 0.5 × (depth / critical) + 0.3 × (duration / 2hr) + 0.2 × log(flow_acc)
Mud Risk   = 0.6 × soil_susceptibility + 0.4 × saturation × soil_susceptibility
```

## GIS Integration

**QGIS** — Load output GeoTIFFs directly as raster layers. Import `drainage_plan.geojson` as a vector layer. CRS: EPSG:25832 (UTM Zone 32N / ETRS89).

**ArcGIS Pro** — Add rasters from the output folder. Import GeoJSON drainage features. Coordinate system: ETRS 1989 UTM Zone 32N.

## Customisation

### Simulation Parameters

Edit `config/settings.py`:

```python
@dataclass
class SimulationParams:
    simulation_duration_hours: float = 4.0
    time_step_minutes: float = 5.0
    flood_threshold_m: float = 0.05
    critical_flood_depth_m: float = 0.15
```

### Custom Soil Types

```python
SOIL.properties["NEW_CODE"] = {
    "infiltration_rate": 0.65,
    "mud_susceptibility": 0.35,
    "name": "Custom soil type"
}
```

### Zone Priority Weights

```python
ZONE_WEIGHTS.weights["vip_area"] = 0.98
```

## Troubleshooting

**"No DTM tiles found"** — Verify the `dtm_folder` path in `settings.py` and confirm files match the pattern `DTM_1km_*.tif`.

**"Soil data folder not found"** — Confirm the shapefile path resolves to a `.shp` file and that companion files (`.shx`, `.dbf`, `.prj`) are present in the same directory.

**Memory issues** — Reduce `analysis_resolution_m` in `settings.py`, or constrain the analysis to a smaller geographic area using the `bounds` parameter.

## License

MIT License — free for educational and commercial use.

---

*Built for Roskilde Festival Climate Challenge 2026*
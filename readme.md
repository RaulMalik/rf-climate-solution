![Roskilde Festival 2026: climate-robust infrastructure](output/BANNER.png)

When it rains hard at Roskilde Festival, campsites turn to mud and low ground fills with water. This is a
geospatial pipeline in Python that reads Denmark's national terrain model and soil map, simulates five storms
from drizzle to cloudburst, and scores flood and mud risk for each of the festival's 40 zones. From the same
terrain it proposes where ditches and retention ponds should go, and how far a given budget reaches. Built for
the Roskilde Festival Climate Challenge 2026, on open Danish data only, so it can be rerun next year or for
another event.

**[Full write-up on raulmalik.com](https://raulmalik.com/roskilde)**

| | |
|---|---|
| **109 ha** | festival ground analysed, split into 40 zones on a 2 m grid |
| **36%** | of the mapped area under at least 5 cm of water in a 30 mm/h cloudburst |
| **34 / 40** | zones above the high-risk line, every one of them because of mud |
| **750** | drainage features placed from the terrain: 610 ditches, 130 interception ditches, 10 ponds |

## What it found

- **Soil beats rain.** Most of the site sits on clayey till, which scores 0.08 on infiltration and 0.95 on mud
  susceptibility. That explains more of the mud than any rainfall statistic.
- **Flood and mud are different problems.** Flood risk follows the terrain and collects in a few low places. Mud
  risk follows the soil and covers nearly everything.
- **Mud is not a rare-event problem.** The soil counts as saturated after about 30 mm has soaked in, so a
  moderate four-hour shower gives the same mud risk as a cloudburst. Drainage sized only for the worst storm
  will not fix it.
- **Flooding is far from linear.** Up to 15 mm/h very little floods. At 30 mm/h more than a third of the area
  is under water, and the deepest depressions hold over two metres.

<p align="center"><img src="output/zone_risk_map.png" alt="Flood risk and mud risk for each of the 40 festival zones in the extreme scenario. Flood risk is patchy, mud risk is high almost everywhere"></p>

## How it works

```mermaid
flowchart LR
    A["Data<br/>terrain model, GEUS soil map,<br/>festival layout"] --> B["Terrain<br/>slope, D8 flow,<br/>accumulation, TWI"]
    B --> C["Rain<br/>5 storms × 4 h,<br/>5-min steps"]
    C --> D["Risk<br/>flood and mud index<br/>per cell and zone"]
    D --> E["Drainage<br/>ditches and ponds,<br/>ranked per krone"]
```

Each stage writes its results to disk, so a later stage never has to guess what an earlier one did.

| Stage | What it does |
|---|---|
| **Data** | Loads the national terrain model (0.4 m, resampled to a 2 m grid of about four million cells), the GEUS soil map at 1:25,000 and the festival's 2026 zone layout |
| **Terrain** | Slope, D8 flow direction, flow accumulation and the Topographic Wetness Index. Shallow dips are filled and the 363 real depressions are kept |
| **Rain** | Rain falls, the soil absorbs what it can at its own rate, and the rest runs downhill at a speed from Manning's equation. Depth and duration are tracked per cell |
| **Risk** | A flood index and a mud index for every cell, averaged for each zone and weighted by the zone's priority |
| **Drainage** | Ditches along high-flow paths, interception ditches upslope of important zones, ponds in natural depressions. Each is costed with Danish unit prices |

<p align="center"><img src="output/terrain_overview.png" alt="Elevation, slope and flow accumulation across the festival site, derived from the terrain model"></p>

### Rain scenarios

Five storms, each four hours long in five-minute steps:

| Scenario | Intensity | Return period | Mean flood risk |
|---|---|---|---|
| Light | 2.5 mm/h | ~6 months | 0.03 |
| Moderate | 7.5 mm/h | ~1 year | 0.04 |
| Heavy | 15 mm/h | ~5 years | 0.08 |
| Extreme (cloudburst) | 30 mm/h | ~10 years | 0.27 |
| Catastrophic | 50 mm/h | ~50 years | 0.46 |

### Risk

```
flood risk = 0.5 × depth / critical depth + 0.3 × duration / 2 h + 0.2 × log(flow accumulation)
mud risk   = 0.6 × soil susceptibility + 0.4 × saturation × soil susceptibility
TWI        = ln(a / tan β)     a: specific catchment area, β: local slope
```

Every GEUS soil code maps to an infiltration rate and a mud susceptibility: sand and gravel 0.7–0.9
infiltration, mixed sediments 0.3–0.7, clay and silt 0.05–0.3.

### Drainage and budget

A feature's benefit rewards upstream catchment, local risk and the priority of the zone it protects. With a
budget, a greedy optimiser sorts every feature by benefit per krone and buys from the top until the money runs
out, skipping anything that overlaps a feature it already chose.

| Feature | Fixed cost | Variable cost |
|---|---|---|
| Retention pond | 50,000 DKK | 800 DKK/m² |
| Drainage ditch | | 350 DKK/m |
| Interception ditch | | 250 DKK/m |
| Drain point | 15,000 DKK | |

A 1.30× overhead covers mobilisation (5%), contingency (15%) and engineering (10%). All of it is editable in
`config/costs.py`.

<p align="center"><img src="output/drainage_plan.png" alt="The proposed drainage plan: ditches, interception ditches and retention ponds over the festival zones"></p>

## Limits

- **The after picture is an assumption, not a simulation.** The before and after comparison
  (`output/before_after_comparison.png`) multiplies the risk map by an assumed drainage effectiveness of 35%,
  weighted up for flooding and down for mud. It does not rerun the storm with the ditches in place, so its 47%
  flood and 28% mud reductions are a planning scenario. Rerunning the hydraulic simulation with the features cut
  into the terrain is the next thing to build.
- **Unit prices are indicative** Danish construction costs, not quotes.
- **Soil properties come from a legend mapping**, not from field measurements on the site.

## Run it

```sh
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python main.py                              # full analysis, results in output/
python main.py --output ./results --debug
python budget_analysis.py --budget 5000000  # best plan for 5 million DKK
python budget_analysis.py --compare         # several budget levels side by side
python budget_analysis.py --costs           # print the cost table
```

Point `DATA_ROOT` in `config/settings.py` at your data folder first.

<details>
<summary>Input data</summary>

| Dataset | Format | Notes |
|---|---|---|
| DTM (Danish terrain model) | GeoTIFF | 0.4 m elevation tiles, `DTM_1km_*.tif` |
| Point cloud | LAZ | LiDAR, optional |
| GeoDanmark | GeoPackage | infrastructure reference |
| GEUS Jordartskort | Shapefile | soil and geology polygons, with `.shx`, `.dbf`, `.prj` |
| Festival layout | GeoJSON | zone polygons with `name` and `zone_type`, in `RoskildeData/` |

`zone_type` sets the zone's priority weight: `main_stage` 1.0, `stage` 0.95, `food_court` 0.90, `camping` and
`tent` 0.85, `pathway` 0.80, `service` 0.75, `parking` 0.60, `storage` 0.50, anything else 0.70. Add your own in
`ZONE_WEIGHTS.weights`.

</details>

<details>
<summary>Outputs</summary>

| File | Contents |
|---|---|
| `terrain_overview.png` | elevation, slope and flow accumulation |
| `risk_maps_extreme.png`, `zone_risk_summary.png` | flood and mud risk, per cell and per zone |
| `scenario_comparison.png` | risk across the five storms |
| `drainage_plan.png`, `drainage_plan.geojson` | proposed features, as an image and as vectors |
| `flood_risk.tif`, `mud_risk.tif` | risk rasters |
| `climate_risk_report.html` | full report |
| `analysis_summary.json` | machine-readable results |

Everything is in EPSG:25832 (ETRS89 / UTM zone 32N), so the GeoTIFFs and GeoJSON load directly in QGIS or
ArcGIS Pro.

</details>

<details>
<summary>Use it from Python</summary>

```python
from pathlib import Path
from main import RoskildeClimateAnalysis

results = RoskildeClimateAnalysis(output_dir=Path("./output")).run_full_analysis()
print(results["status"], results["outputs"])
```

```python
from src.budget_optimizer import BudgetOptimizer
from config.costs import InfrastructureCosts

optimizer = BudgetOptimizer(costs=InfrastructureCosts(drainage_ditch_per_m=400.0))
optimizer.generate_candidates(elevation, slope, flow_acc, flood_risk, mud_risk, transform, festival_zones)
result = optimizer.optimize(budget=5_000_000)
result.to_geodataframe().to_file("drainage_5M.geojson", driver="GeoJSON")
```

Simulation settings (duration, time step, flood thresholds) live in `SimulationParams` in `config/settings.py`,
and soil codes in `SOIL.properties`.

</details>

<details>
<summary>Troubleshooting</summary>

- **"No DTM tiles found"**: check `dtm_folder` in `config/settings.py` and that the files match `DTM_1km_*.tif`.
- **"Soil data folder not found"**: the path must reach a `.shp` file, with its `.shx`, `.dbf` and `.prj` beside
  it.
- **Out of memory**: raise `analysis_resolution_m` in `config/settings.py` (2 m by default) to use a coarser grid.

</details>

## Layout

```
config/settings.py      paths, simulation parameters, soil properties, zone weights
config/costs.py         unit prices and overhead
src/                    data loading, terrain, rain simulation, drainage and budget optimisers, plots
main.py                 full analysis
budget_analysis.py      budget-constrained plans
RoskildeData/           festival layout and soil legend
output/                 figures from the saved run
```

MIT licence.

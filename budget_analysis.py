#!/usr/bin/env python3
"""
Budget-Constrained Drainage Optimization Script
Run this to optimize drainage infrastructure within a specific budget.

Usage:
    python budget_analysis.py --budget 5000000
    python budget_analysis.py --budget 3000000
    python budget_analysis.py --compare
    python budget_analysis.py --costs
"""

import argparse
import logging
from pathlib import Path
import sys
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from rasterio.features import rasterize

from config.settings import PATHS, SIM_PARAMS, SOIL, CRS_UTM32
from config.costs import InfrastructureCosts, format_budget, DEFAULT_COSTS, DEFAULT_BENEFITS
from src.data_loader import DataLoader
from src.terrain_analysis import TerrainAnalyzer
from src.rain_simulation import RainSimulator, MultiScenarioAnalyzer
from src.budget_optimizer import BudgetOptimizer, BudgetOptimizationResult

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_cost_structure():
    costs = DEFAULT_COSTS

    print("\n" + "=" * 60)
    print("INFRASTRUCTURE COST STRUCTURE (2026 DKK)")
    print("=" * 60)
    print("\nRETENTION BASINS:")
    print(f"  Fixed cost per basin:     {format_budget(costs.retention_basin_fixed)}")
    print(f"  Variable cost per m²:     {costs.retention_basin_per_m2:.0f} DKK")
    print(
        f"  Typical basin (500 m²):   {format_budget(costs.retention_basin_fixed + 500 * costs.retention_basin_per_m2)}")

    print("\nDRAINAGE DITCHES:")
    print(f"  Cost per linear meter:    {costs.drainage_ditch_per_m:.0f} DKK")
    print(f"  Typical segment (50m):    {format_budget(50 * costs.drainage_ditch_per_m)}")

    print("\nINTERCEPTION DITCHES:")
    print(f"  Cost per linear meter:    {costs.interception_ditch_per_m:.0f} DKK")
    print(f"  Typical segment (100m):   {format_budget(100 * costs.interception_ditch_per_m)}")

    print("\nDRAIN POINTS:")
    print(f"  Fixed cost per point:     {format_budget(costs.drain_point_fixed)}")

    print("\nOVERHEAD & CONTINGENCY:")
    print(f"  Mobilization:             {costs.mobilization_percent:.0%}")
    print(f"  Contingency:              {costs.contingency_percent:.0%}")
    print(f"  Design/Engineering:       {costs.design_engineering_percent:.0%}")
    print(f"  Total multiplier:         {costs.total_multiplier():.2f}x")

    print("\nLABOR RATES (reference):")
    print(f"  Excavator + operator:     {costs.excavator_per_hour:.0f} DKK/hour")
    print(f"  General laborer:          {costs.laborer_per_hour:.0f} DKK/hour")
    print(f"  Surveyor:                 {costs.surveyor_per_hour:.0f} DKK/hour")
    print("=" * 60 + "\n")


def load_all_data():
    logger.info("=" * 60)
    logger.info("LOADING DATA")
    logger.info("=" * 60)

    data_loader = DataLoader(PATHS)

    logger.info("[1/4] Loading festival layout...")
    festival_zones = data_loader.load_festival_layout()
    logger.info(f"      Loaded {len(festival_zones)} zones, area: {festival_zones.geometry.area.sum() / 10000:.1f} ha")

    bounds = data_loader.get_festival_bounds(buffer_m=200)
    fest_bounds = festival_zones.total_bounds
    logger.info(
        f"      Festival bounds: E {fest_bounds[0]:.0f}-{fest_bounds[2]:.0f}, N {fest_bounds[1]:.0f}-{fest_bounds[3]:.0f}")

    logger.info("[2/4] Loading DTM...")
    elevation, metadata = load_dtm_improved(data_loader, fest_bounds)
    logger.info(f"      DTM shape: {elevation.shape}, resolution: {metadata['resolution']}m")

    logger.info("[3/4] Loading soil data...")
    soil_gdf = data_loader.load_soil_data(bounds=bounds)
    logger.info(f"      Loaded {len(soil_gdf)} soil polygons")

    infiltration, mud_susceptibility = rasterize_soil(
        soil_gdf, elevation.shape, metadata['transform']
    )

    logger.info("[4/4] Running terrain analysis...")
    terrain = TerrainAnalyzer(elevation, metadata['resolution'])
    slope = terrain.compute_slope()
    aspect = terrain.compute_aspect()
    flow_dir = terrain.compute_flow_direction()
    flow_acc = terrain.compute_flow_accumulation()
    twi = terrain.compute_twi()
    depressions = terrain.find_depressions()

    logger.info(f"      Slope: mean={np.nanmean(slope):.2f}°, max={np.nanmax(slope):.2f}°")
    logger.info(f"      Found {len(depressions)} natural depressions")

    return {
        'festival_zones': festival_zones,
        'elevation': elevation,
        'slope': slope,
        'aspect': aspect,
        'flow_dir': flow_dir,
        'flow_acc': flow_acc,
        'twi': twi,
        'depressions': depressions,
        'infiltration': infiltration,
        'mud_susceptibility': mud_susceptibility,
        'metadata': metadata,
        'transform': metadata['transform'],
        'resolution': metadata['resolution']
    }


def load_dtm_improved(data_loader, fest_bounds, buffer=200):
    import rasterio
    from rasterio.merge import merge
    from shapely.geometry import box

    tiles = data_loader.list_dtm_tiles()
    logger.info(f"      Found {len(tiles)} total DTM tiles")

    festival_box = box(
        fest_bounds[0] - buffer,
        fest_bounds[1] - buffer,
        fest_bounds[2] + buffer,
        fest_bounds[3] + buffer
    )

    overlapping = []
    for tile_path in tiles:
        try:
            with rasterio.open(tile_path) as src:
                tile_bounds = src.bounds
                tile_box = box(tile_bounds.left, tile_bounds.bottom,
                               tile_bounds.right, tile_bounds.top)
                if tile_box.intersects(festival_box):
                    overlapping.append(tile_path)
        except Exception as e:
            continue

    logger.info(f"      {len(overlapping)} tiles overlap festival area")

    if not overlapping:
        raise ValueError("No DTM tiles found covering the festival area!")

    datasets = [rasterio.open(p) for p in overlapping]
    merged, merged_transform = merge(datasets)

    profile = datasets[0].profile.copy()

    for ds in datasets:
        ds.close()

    native_res = abs(merged_transform[0])
    target_res = SIM_PARAMS.analysis_resolution_m

    if native_res < target_res:
        scale = int(target_res / native_res)
        resampled = merged[0, ::scale, ::scale]

        new_transform = rasterio.Affine(
            merged_transform.a * scale,
            merged_transform.b,
            merged_transform.c,
            merged_transform.d,
            merged_transform.e * scale,
            merged_transform.f
        )

        logger.info(f"      Resampled from {native_res}m to {target_res}m")

        return resampled, {
            'transform': new_transform,
            'resolution': target_res,
            'crs': profile.get('crs', CRS_UTM32)
        }
    else:
        return merged[0], {
            'transform': merged_transform,
            'resolution': native_res,
            'crs': profile.get('crs', CRS_UTM32)
        }


def rasterize_soil(soil_gdf, shape, transform):
    infiltration = np.full(shape, 0.3, dtype=np.float32)
    mud_susceptibility = np.full(shape, 0.5, dtype=np.float32)

    if soil_gdf is None or len(soil_gdf) == 0:
        return infiltration, mud_susceptibility

    code_col = None
    for col in ['tsym', 'TSYM', 'jsym1', 'JSYM1', 'legend', 'code']:
        if col in soil_gdf.columns:
            code_col = col
            break

    if code_col is None:
        logger.warning("No soil code column found, using defaults")
        return infiltration, mud_susceptibility

    for idx, row in soil_gdf.iterrows():
        code = str(row[code_col]).upper()[:2] if row[code_col] else None

        if code and code in SOIL.properties:
            props = SOIL.properties[code]

            try:
                mask = rasterize(
                    [(row.geometry, 1)],
                    out_shape=shape,
                    transform=transform,
                    fill=0,
                    dtype=np.uint8
                )

                infiltration[mask == 1] = props['infiltration_rate']
                mud_susceptibility[mask == 1] = props['mud_susceptibility']
            except:
                continue

    return infiltration, mud_susceptibility


def run_rain_simulations(data: dict):
    logger.info("=" * 60)
    logger.info("RUNNING RAIN SIMULATIONS")
    logger.info("=" * 60)

    scenarios = [
        ('light', 2.5),
        ('moderate', 7.5),
        ('heavy', 15.0),
        ('extreme', 30.0),
        ('catastrophic', 50.0)
    ]

    simulator = RainSimulator(
        elevation=data['elevation'],
        slope=data['slope'],
        infiltration=data['infiltration'],
        resolution=data['resolution']
    )

    results = {}

    for name, intensity in scenarios:
        logger.info(f"  Simulating {name} ({intensity} mm/hr)...")
        result = simulator.simulate_rain(
            intensity_mm_hr=intensity,
            duration_hours=4.0
        )
        results[name] = result
        logger.info(f"    Max depth: {result.max_depth:.3f}m, Mean flood risk: {result.flood_risk.mean():.3f}")

    return results


def run_budget_optimization(data: dict, sim_results: dict, budget: float):
    logger.info("=" * 60)
    logger.info(f"BUDGET OPTIMIZATION: {format_budget(budget)}")
    logger.info("=" * 60)

    extreme = sim_results['extreme']

    optimizer = BudgetOptimizer()

    logger.info("  Generating candidate features...")
    candidates = optimizer.generate_candidates(
        elevation=data['elevation'],
        slope=data['slope'],
        flow_acc=data['flow_acc'],
        flood_risk=extreme.flood_risk,
        mud_risk=extreme.mud_risk,
        transform=data['transform'],
        festival_zones=data['festival_zones']
    )
    logger.info(f"    Total candidates: {len(candidates)}")

    logger.info(f"  Optimizing for budget {format_budget(budget)}...")
    result = optimizer.optimize(budget, candidates)

    print(result.summary())

    return result, candidates


def simulate_intervention_effect(
        flood_risk_before: np.ndarray,
        mud_risk_before: np.ndarray,
        optimization_result: BudgetOptimizationResult,
        transform: object,
        shape: tuple
) -> tuple:
    from scipy.ndimage import gaussian_filter

    flood_risk_after = flood_risk_before.copy()
    mud_risk_after = mud_risk_before.copy()

    benefits = DEFAULT_BENEFITS

    for feature in optimization_result.selected_features:
        geom = feature.geometry
        ftype = feature.feature_type

        if ftype == 'retention_basin':
            influence_radius = benefits.retention_basin_influence_radius
            flood_reduction = benefits.retention_basin_flood_reduction
            mud_reduction = benefits.retention_basin_mud_reduction
        elif ftype == 'ditch':
            influence_radius = benefits.drainage_ditch_influence_width
            flood_reduction = benefits.drainage_ditch_flood_reduction
            mud_reduction = benefits.drainage_ditch_mud_reduction
        elif ftype == 'interception_ditch':
            influence_radius = benefits.interception_ditch_influence_depth
            flood_reduction = benefits.interception_ditch_flood_reduction
            mud_reduction = benefits.interception_ditch_mud_reduction
        else:
            continue

        try:
            influence_zone = geom.buffer(influence_radius)

            mask = rasterize(
                [(influence_zone, 1)],
                out_shape=shape,
                transform=transform,
                fill=0,
                dtype=np.uint8
            )

            zone_mask = mask == 1

            if np.any(zone_mask):
                flood_risk_after[zone_mask] *= (1 - flood_reduction)
                mud_risk_after[zone_mask] *= (1 - mud_reduction)
        except:
            continue

    flood_risk_after = gaussian_filter(flood_risk_after, sigma=2)
    mud_risk_after = gaussian_filter(mud_risk_after, sigma=1)

    flood_risk_after = np.minimum(flood_risk_after, flood_risk_before)
    mud_risk_after = np.minimum(mud_risk_after, mud_risk_before)

    flood_risk_after = np.clip(flood_risk_after, 0, 1)
    mud_risk_after = np.clip(mud_risk_after, 0, 1)

    return flood_risk_after, mud_risk_after


def create_all_visualizations(
        data: dict,
        sim_results: dict,
        optimization_result: BudgetOptimizationResult,
        flood_risk_after: np.ndarray,
        mud_risk_after: np.ndarray,
        budget: float,
        output_dir: Path
):
    logger.info("=" * 60)
    logger.info("CREATING VISUALIZATIONS")
    logger.info("=" * 60)

    extreme = sim_results['extreme']
    transform = data['transform']
    shape = data['elevation'].shape
    fest_zones = data['festival_zones']

    fest_bounds = fest_zones.total_bounds
    buffer = 100
    zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
    zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)

    extent = [
        transform.c,
        transform.c + shape[1] * transform.a,
        transform.f + shape[0] * transform.e,
        transform.f
    ]

    flood_cmap = mcolors.LinearSegmentedColormap.from_list(
        'flood', ['#e8f4f8', '#3498db', '#2980b9', '#1a5276', '#0b2545']
    )
    mud_cmap = mcolors.LinearSegmentedColormap.from_list(
        'mud', ['#faf8f5', '#d4a574', '#a0522d', '#654321', '#3d2314']
    )

    logger.info("  [1/6] Creating before/after comparison...")

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    budget_str = format_budget(budget)

    flood_before_mean = np.nanmean(extreme.flood_risk)
    flood_after_mean = np.nanmean(flood_risk_after)
    flood_reduction_pct = (1 - flood_after_mean / flood_before_mean) * 100 if flood_before_mean > 0 else 0

    mud_before_mean = np.nanmean(extreme.mud_risk)
    mud_after_mean = np.nanmean(mud_risk_after)
    mud_reduction_pct = (1 - mud_after_mean / mud_before_mean) * 100 if mud_before_mean > 0 else 0

    high_risk_before = np.mean(extreme.flood_risk > 0.4) * 100
    high_risk_after = np.mean(flood_risk_after > 0.4) * 100

    mud_high_before = np.mean(extreme.mud_risk > 0.6) * 100
    mud_high_after = np.mean(mud_risk_after > 0.6) * 100

    ax = axes[0, 0]
    ax.imshow(extreme.flood_risk, cmap=flood_cmap, vmin=0, vmax=1,
              extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('FLOOD RISK - BEFORE INTERVENTION', fontweight='bold', color='#c0392b')
    ax.text(0.02, 0.98, f'Mean Risk: {flood_before_mean:.2f}\nHigh Risk Area: {high_risk_before:.1f}%',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')

    ax = axes[0, 1]
    ax.imshow(flood_risk_after, cmap=flood_cmap, vmin=0, vmax=1,
              extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    overlay_drainage(ax, optimization_result)
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('FLOOD RISK - AFTER INTERVENTION', fontweight='bold', color='#27ae60')
    ax.text(0.02, 0.98,
            f'Mean Risk: {flood_after_mean:.2f}\nHigh Risk Area: {high_risk_after:.1f}%\n{flood_reduction_pct:.0f}% Reduction',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#d5f5e3', alpha=0.9))
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')

    ax = axes[1, 0]
    ax.imshow(extreme.mud_risk, cmap=mud_cmap, vmin=0, vmax=1,
              extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('MUD RISK - BEFORE INTERVENTION', fontweight='bold', color='#c0392b')
    ax.text(0.02, 0.98, f'Mean Risk: {mud_before_mean:.2f}\nHigh Risk Area: {mud_high_before:.1f}%',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')

    ax = axes[1, 1]
    ax.imshow(mud_risk_after, cmap=mud_cmap, vmin=0, vmax=1,
              extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    overlay_drainage(ax, optimization_result)
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('MUD RISK - AFTER INTERVENTION', fontweight='bold', color='#27ae60')
    ax.text(0.02, 0.98,
            f'Mean Risk: {mud_after_mean:.2f}\nHigh Risk Area: {mud_high_after:.1f}%\n{mud_reduction_pct:.0f}% Reduction',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='#d5f5e3', alpha=0.9))
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')

    legend_elements = [
        Patch(facecolor='#27ae60', alpha=0.6, label=f'Retention Basins ({optimization_result.retention_basins})'),
        Line2D([0], [0], color='#3498db', linewidth=3,
               label=f'Drainage Ditches ({optimization_result.drainage_ditches})'),
        Line2D([0], [0], color='#9b59b6', linewidth=3,
               label=f'Interception Ditches ({optimization_result.interception_ditches})'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=10)

    plt.suptitle(
        f'ROSKILDE FESTIVAL - CLIMATE RESILIENCE: BEFORE vs AFTER\nBudget: {budget_str} | Features: {len(optimization_result.selected_features)}',
        fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    plt.savefig(output_dir / 'before_after_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"      Saved: before_after_comparison.png")

    logger.info("  [2/6] Creating zone risk map...")
    create_zone_risk_map(data, extreme, flood_risk_after, mud_risk_after,
                         optimization_result, output_dir)

    logger.info("  [3/6] Creating drainage plan...")
    create_drainage_plan(data, extreme, optimization_result, budget, output_dir)

    logger.info("  [4/6] Creating terrain overview...")
    create_terrain_overview(data, output_dir)

    logger.info("  [5/6] Creating scenario comparison...")
    create_scenario_comparison(sim_results, output_dir)

    logger.info("  [6/6] Creating zone comparison table...")
    create_zone_comparison_table(data, extreme, flood_risk_after, mud_risk_after, output_dir)

    logger.info("  All visualizations complete!")


def overlay_zones(ax, zones: gpd.GeoDataFrame, color='white', linewidth=1.5):
    for idx, row in zones.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == 'Polygon':
            x, y = geom.exterior.xy
            ax.plot(x, y, color=color, linewidth=linewidth, alpha=0.8)
        elif geom.geom_type == 'MultiPolygon':
            for poly in geom.geoms:
                x, y = poly.exterior.xy
                ax.plot(x, y, color=color, linewidth=linewidth, alpha=0.8)


def overlay_drainage(ax, result: BudgetOptimizationResult):
    colors = {
        'retention_basin': '#27ae60',
        'ditch': '#3498db',
        'interception_ditch': '#9b59b6',
        'drain_point': '#e74c3c'
    }

    for feature in result.selected_features:
        geom = feature.geometry
        color = colors.get(feature.feature_type, '#7f8c8d')

        if geom.geom_type == 'Point':
            ax.plot(geom.x, geom.y, 'o', color=color, markersize=6,
                    markeredgecolor='white', markeredgewidth=1)
        elif geom.geom_type == 'LineString':
            x, y = geom.xy
            ax.plot(x, y, color=color, linewidth=2, alpha=0.8)
        elif geom.geom_type == 'Polygon':
            x, y = geom.exterior.xy
            ax.fill(x, y, color=color, alpha=0.5, edgecolor=color, linewidth=1.5)


def create_zone_risk_map(data, extreme, flood_after, mud_after, result, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    transform = data['transform']
    shape = data['elevation'].shape
    fest_zones = data['festival_zones']

    fest_bounds = fest_zones.total_bounds
    buffer = 100
    zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
    zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)

    extent = [
        transform.c,
        transform.c + shape[1] * transform.a,
        transform.f + shape[0] * transform.e,
        transform.f
    ]

    flood_cmap = mcolors.LinearSegmentedColormap.from_list(
        'flood', ['#e8f4f8', '#3498db', '#2980b9', '#1a5276', '#0b2545']
    )
    mud_cmap = mcolors.LinearSegmentedColormap.from_list(
        'mud', ['#faf8f5', '#d4a574', '#a0522d', '#654321', '#3d2314']
    )

    ax = axes[0]
    im = ax.imshow(flood_after, cmap=flood_cmap, vmin=0, vmax=1,
                   extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    overlay_drainage(ax, result)

    for idx, row in fest_zones.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        centroid = geom.centroid
        name = row.get('name', '')[:15]

        try:
            mask = rasterize([(geom, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8)
            zone_risk = np.nanmean(flood_after[mask == 1])
            ax.text(centroid.x, centroid.y, f'{name}\n{zone_risk:.2f}',
                    fontsize=6, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        except:
            pass

    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Flood Risk by Zone (After)', fontweight='bold')
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    plt.colorbar(im, ax=ax, label='Flood Risk Index')

    ax = axes[1]
    im = ax.imshow(mud_after, cmap=mud_cmap, vmin=0, vmax=1,
                   extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    overlay_drainage(ax, result)

    for idx, row in fest_zones.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        centroid = geom.centroid
        name = row.get('name', '')[:15]

        try:
            mask = rasterize([(geom, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8)
            zone_risk = np.nanmean(mud_after[mask == 1])
            ax.text(centroid.x, centroid.y, f'{name}\n{zone_risk:.2f}',
                    fontsize=6, ha='center', va='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        except:
            pass

    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Mud Risk by Zone (After)', fontweight='bold')
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')
    plt.colorbar(im, ax=ax, label='Mud Risk Index')

    plt.suptitle('Risk Assessment by Festival Zone - After Budget-Constrained Intervention',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'zone_risk_map.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"      Saved: zone_risk_map.png")


def create_drainage_plan(data, extreme, result, budget, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    transform = data['transform']
    shape = data['elevation'].shape
    fest_zones = data['festival_zones']

    fest_bounds = fest_zones.total_bounds
    buffer = 100
    zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
    zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)

    extent = [
        transform.c,
        transform.c + shape[1] * transform.a,
        transform.f + shape[0] * transform.e,
        transform.f
    ]

    combined_risk = 0.6 * extreme.flood_risk + 0.4 * extreme.mud_risk
    risk_cmap = mcolors.LinearSegmentedColormap.from_list(
        'risk', ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
    )

    ax = axes[0]
    ax.imshow(combined_risk, cmap=risk_cmap, vmin=0, vmax=1,
              extent=extent, origin='upper')
    overlay_zones(ax, fest_zones)
    overlay_drainage(ax, result)
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Risk Map with Proposed Drainage', fontweight='bold')
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')

    legend_elements = [
        Patch(facecolor='#27ae60', alpha=0.6, label='Retention Basin'),
        Line2D([0], [0], color='#3498db', linewidth=3, label='Drainage Ditch'),
        Line2D([0], [0], color='#9b59b6', linewidth=3, label='Interception Ditch'),
        Line2D([0], [0], color='#e74c3c', marker='o', markersize=8, label='Drain Point', linestyle='None'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

    ax = axes[1]

    twi_display = np.clip(data['twi'], 0, 15)
    ax.imshow(twi_display, cmap='YlGnBu', extent=extent, origin='upper', alpha=0.8)
    overlay_zones(ax, fest_zones, color='black')
    overlay_drainage(ax, result)
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Terrain Wetness Index (TWI) Context', fontweight='bold')
    ax.set_xlabel('Easting (m)')
    ax.set_ylabel('Northing (m)')

    plt.suptitle(
        f'Proposed Drainage Infrastructure | Budget: {format_budget(budget)} | Features: {len(result.selected_features)}',
        fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'drainage_plan.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"      Saved: drainage_plan.png")


def create_terrain_overview(data, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    transform = data['transform']
    shape = data['elevation'].shape
    fest_zones = data['festival_zones']

    fest_bounds = fest_zones.total_bounds
    buffer = 100
    zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
    zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)

    extent = [
        transform.c,
        transform.c + shape[1] * transform.a,
        transform.f + shape[0] * transform.e,
        transform.f
    ]

    ax = axes[0, 0]
    im = ax.imshow(data['elevation'], cmap='terrain', extent=extent, origin='upper')
    overlay_zones(ax, fest_zones, color='black')
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Elevation (m)', fontweight='bold')
    plt.colorbar(im, ax=ax, label='Meters')

    ax = axes[0, 1]
    im = ax.imshow(data['slope'], cmap='YlOrRd', vmin=0, vmax=15, extent=extent, origin='upper')
    overlay_zones(ax, fest_zones, color='black')
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Slope (degrees)', fontweight='bold')
    plt.colorbar(im, ax=ax, label='Degrees')

    ax = axes[1, 0]
    flow_log = np.log10(data['flow_acc'] + 1)
    im = ax.imshow(flow_log, cmap='Blues', extent=extent, origin='upper')
    overlay_zones(ax, fest_zones, color='black')
    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Flow Accumulation (log10)', fontweight='bold')
    plt.colorbar(im, ax=ax, label='log10(cells)')

    ax = axes[1, 1]

    dx = np.gradient(data['elevation'], axis=1)
    dy = np.gradient(data['elevation'], axis=0)
    slope = np.arctan(np.sqrt(dx ** 2 + dy ** 2))
    aspect = np.arctan2(-dx, dy)
    az_rad = np.radians(315)
    alt_rad = np.radians(45)
    hillshade = np.sin(alt_rad) * np.cos(slope) + np.cos(alt_rad) * np.sin(slope) * np.cos(az_rad - aspect)

    ax.imshow(hillshade, cmap='gray', extent=extent, origin='upper')

    zone_colors = plt.cm.tab20(np.linspace(0, 1, len(fest_zones)))
    for (idx, row), color in zip(fest_zones.iterrows(), zone_colors):
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == 'Polygon':
            x, y = geom.exterior.xy
            ax.fill(x, y, color=color, alpha=0.4, edgecolor=color, linewidth=1.5)
        elif geom.geom_type == 'MultiPolygon':
            for poly in geom.geoms:
                x, y = poly.exterior.xy
                ax.fill(x, y, color=color, alpha=0.4, edgecolor=color, linewidth=1.5)

    ax.set_xlim(zoom_xlim)
    ax.set_ylim(zoom_ylim)
    ax.set_title('Hillshade with Festival Zones', fontweight='bold')

    for ax in axes.flat:
        ax.set_xlabel('Easting (m)')
        ax.set_ylabel('Northing (m)')

    plt.suptitle('Terrain Overview', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'terrain_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"      Saved: terrain_overview.png")


def create_scenario_comparison(sim_results, output_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    scenarios = ['light', 'moderate', 'heavy', 'extreme', 'catastrophic']
    flood_risks = [np.nanmean(sim_results[s].flood_risk) for s in scenarios]

    colors = ['#f1c40f', '#f39c12', '#e67e22', '#e74c3c', '#8e44ad']
    bars = ax.bar(scenarios, flood_risks, color=colors, edgecolor='black')

    for bar, risk in zip(bars, flood_risks):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{risk:.2f}', ha='center', fontweight='bold')

    ax.set_xlabel('Rain Scenario', fontsize=12)
    ax.set_ylabel('Mean Flood Risk', fontsize=12)
    ax.set_title('Risk Comparison Across Rain Scenarios', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(flood_risks) * 1.2)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'scenario_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"      Saved: scenario_comparison.png")


def create_zone_comparison_table(data, extreme, flood_after, mud_after, output_dir):
    fest_zones = data['festival_zones']
    transform = data['transform']
    shape = data['elevation'].shape

    zone_data = []
    for idx, row in fest_zones.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        name = row.get('name', f'Zone_{idx}')
        zone_type = row.get('zone_type', 'unknown')
        area = geom.area / 10000

        try:
            mask = rasterize([(geom, 1)], out_shape=shape, transform=transform, fill=0, dtype=np.uint8)
            zone_mask = mask == 1

            if np.any(zone_mask):
                flood_before = np.nanmean(extreme.flood_risk[zone_mask])
                flood_after_val = np.nanmean(flood_after[zone_mask])
                mud_before = np.nanmean(extreme.mud_risk[zone_mask])
                mud_after_val = np.nanmean(mud_after[zone_mask])

                flood_change = (flood_after_val - flood_before) / flood_before * 100 if flood_before > 0 else 0
                mud_change = (mud_after_val - mud_before) / mud_before * 100 if mud_before > 0 else 0

                zone_data.append({
                    'name': name[:20],
                    'type': zone_type[:12] if zone_type else 'unknown',
                    'area': area,
                    'flood_before': flood_before,
                    'flood_after': flood_after_val,
                    'flood_change': flood_change,
                    'mud_before': mud_before,
                    'mud_after': mud_after_val,
                    'mud_change': mud_change
                })
        except:
            continue

    zone_data.sort(key=lambda x: x['flood_change'])

    fig, ax = plt.subplots(figsize=(14, max(8, len(zone_data) * 0.4)))
    ax.axis('off')

    headers = ['Zone', 'Type', 'Area\n(ha)', 'Flood\nBefore', 'Flood\nAfter', 'Flood\nChange',
               'Mud\nBefore', 'Mud\nAfter', 'Mud\nChange']

    table_data = []
    for z in zone_data[:20]:
        table_data.append([
            z['name'],
            z['type'],
            f"{z['area']:.2f}",
            f"{z['flood_before']:.2f}",
            f"{z['flood_after']:.2f}",
            f"{z['flood_change']:.0f}%",
            f"{z['mud_before']:.2f}",
            f"{z['mud_after']:.2f}",
            f"{z['mud_change']:.0f}%"
        ])

    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        loc='center',
        cellLoc='center'
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    for row_idx, z in enumerate(zone_data[:20], 1):
        if z['flood_change'] < -30:
            table[(row_idx, 5)].set_facecolor('#27ae60')
        elif z['flood_change'] < -10:
            table[(row_idx, 5)].set_facecolor('#f1c40f')

        if z['mud_change'] < -20:
            table[(row_idx, 8)].set_facecolor('#27ae60')
        elif z['mud_change'] < -10:
            table[(row_idx, 8)].set_facecolor('#f1c40f')

    plt.title('Zone-by-Zone Risk Reduction Analysis', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_dir / 'zone_comparison_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"      Saved: zone_comparison_table.png")


def export_results(data, sim_results, optimization_result, flood_after, mud_after, budget, output_dir):
    logger.info("=" * 60)
    logger.info("EXPORTING RESULTS")
    logger.info("=" * 60)

    extreme = sim_results['extreme']

    logger.info("  Exporting drainage plan GeoJSON...")
    gdf = optimization_result.to_geodataframe()
    if len(gdf) > 0:
        gdf.to_file(output_dir / 'drainage_plan.geojson', driver='GeoJSON')

    logger.info("  Exporting budget summary...")
    with open(output_dir / 'budget_summary.txt', 'w') as f:
        f.write(optimization_result.summary())
        f.write("\n\n")
        f.write("ZONE STATISTICS\n")
        f.write("=" * 60 + "\n")

        for idx, row in data['festival_zones'].iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            name = row.get('name', f'Zone_{idx}')

            try:
                mask = rasterize(
                    [(geom, 1)],
                    out_shape=extreme.flood_risk.shape,
                    transform=data['transform'],
                    fill=0,
                    dtype=np.uint8
                )
                zone_mask = mask == 1

                if np.any(zone_mask):
                    fb = np.nanmean(extreme.flood_risk[zone_mask])
                    fa = np.nanmean(flood_after[zone_mask])
                    mb = np.nanmean(extreme.mud_risk[zone_mask])
                    ma = np.nanmean(mud_after[zone_mask])

                    f.write(f"\n{name}\n")
                    f.write(f"  Flood: {fb:.2f} -> {fa:.2f} ({(fa - fb) / fb * 100:.0f}%)\n")
                    f.write(f"  Mud:   {mb:.2f} -> {ma:.2f} ({(ma - mb) / mb * 100:.0f}%)\n")
            except:
                continue

    logger.info("  Exporting JSON summary...")
    import json

    summary = {
        'budget': budget,
        'budget_formatted': format_budget(budget),
        'total_cost': optimization_result.total_cost,
        'remaining_budget': optimization_result.remaining_budget,
        'utilization': optimization_result.budget_utilization,
        'features': {
            'total': len(optimization_result.selected_features),
            'retention_basins': optimization_result.retention_basins,
            'drainage_ditches': optimization_result.drainage_ditches,
            'interception_ditches': optimization_result.interception_ditches
        },
        'risk_reduction': {
            'flood': optimization_result.flood_risk_reduction,
            'mud': optimization_result.mud_risk_reduction
        },
        'timestamp': datetime.now().isoformat()
    }

    with open(output_dir / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    logger.info("  Export complete!")


def main():
    parser = argparse.ArgumentParser(
        description='Budget-constrained drainage optimization with full visualizations'
    )
    parser.add_argument(
        '--budget', '-b',
        type=float,
        default=5_000_000,
        help='Budget in DKK (default: 5,000,000)'
    )
    parser.add_argument(
        '--compare', '-c',
        action='store_true',
        help='Compare multiple budget levels (text only)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='output_budget',
        help='Output directory (default: output_budget)'
    )
    parser.add_argument(
        '--costs',
        action='store_true',
        help='Print cost structure and exit'
    )

    args = parser.parse_args()

    if args.costs:
        print_cost_structure()
        return 0

    start_time = datetime.now()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("ROSKILDE FESTIVAL CLIMATE ANALYSIS")
    print("Budget-Constrained Optimization")
    print("=" * 60)
    print(f"Budget: {format_budget(args.budget)}")
    print(f"Output: {output_dir}")
    print("=" * 60 + "\n")

    print_cost_structure()

    try:
        data = load_all_data()

        sim_results = run_rain_simulations(data)

        optimization_result, candidates = run_budget_optimization(
            data, sim_results, args.budget
        )

        logger.info("Simulating intervention effects...")
        extreme = sim_results['extreme']
        flood_after, mud_after = simulate_intervention_effect(
            extreme.flood_risk,
            extreme.mud_risk,
            optimization_result,
            data['transform'],
            data['elevation'].shape
        )

        flood_reduction = 1 - np.nanmean(flood_after) / np.nanmean(extreme.flood_risk)
        mud_reduction = 1 - np.nanmean(mud_after) / np.nanmean(extreme.mud_risk)

        logger.info(f"  Actual flood risk reduction: {flood_reduction:.1%}")
        logger.info(f"  Actual mud risk reduction: {mud_reduction:.1%}")

        create_all_visualizations(
            data, sim_results, optimization_result,
            flood_after, mud_after,
            args.budget, output_dir
        )

        export_results(
            data, sim_results, optimization_result,
            flood_after, mud_after,
            args.budget, output_dir
        )

        elapsed = datetime.now() - start_time

        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE")
        print("=" * 60)
        print(f"Budget:           {format_budget(args.budget)}")
        print(f"Features:         {len(optimization_result.selected_features)}")
        print(f"Flood Reduction:  {flood_reduction:.1%}")
        print(f"Mud Reduction:    {mud_reduction:.1%}")
        print(f"Elapsed Time:     {elapsed}")
        print(f"Output Directory: {output_dir}")
        print("=" * 60)

        print(f"\nKey files:")
        print(f"   - {output_dir}/before_after_comparison.png")
        print(f"   - {output_dir}/zone_risk_map.png")
        print(f"   - {output_dir}/drainage_plan.png")
        print(f"   - {output_dir}/terrain_overview.png")
        print(f"   - {output_dir}/drainage_plan.geojson")
        print(f"   - {output_dir}/budget_summary.txt")

    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
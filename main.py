"""
Roskilde Festival Climate-Robust Infrastructure Analysis
Main Orchestrator Script

Usage:
    python main.py [--config CONFIG_PATH] [--output OUTPUT_DIR]
"""

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import geopandas as gpd
import rasterio
import rasterio
from rasterio.features import rasterize

sys.path.insert(0, str(Path(__file__).parent))

from config.settings import PATHS, SOIL, SIM_PARAMS, CRS_UTM32
from src.data_loader import DataLoader
from src.terrain_analysis import TerrainAnalyzer
from src.rain_simulation import RainSimulator, MultiScenarioAnalyzer
from src.drainage_optimizer import DrainageOptimizer, DrainagePlan
from src.visualization import Visualizer, ReportGenerator
from src.enhanced_visualization import (
    EnhancedVisualizer,
    simulate_post_intervention_risk,
    compute_zone_stats_with_risk
)
from src.pitch_generator import NABCPitchGenerator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('analysis.log')
    ]
)
logger = logging.getLogger(__name__)


class RoskildeClimateAnalysis:
    """Main orchestrator for the climate analysis pipeline."""

    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or PATHS.output_folder
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.data_loader = DataLoader()
        self.visualizer = Visualizer(self.output_dir)
        self.enhanced_viz = EnhancedVisualizer(self.output_dir)
        self.report_gen = ReportGenerator(self.output_dir)
        self.pitch_gen = NABCPitchGenerator(self.output_dir)

        self.festival_zones = None
        self.elevation = None
        self.metadata = None
        self.terrain_analyzer = None
        self.soil_data = None
        self.simulation_results = None
        self.drainage_plan = None

        logger.info(f"RoskildeClimateAnalysis initialized. Output: {self.output_dir}")

    def run_full_analysis(self) -> dict:
        """Run the complete analysis pipeline."""
        start_time = datetime.now()
        logger.info("=" * 60)
        logger.info("STARTING ROSKILDE FESTIVAL CLIMATE ANALYSIS")
        logger.info("=" * 60)

        results = {
            "status": "success",
            "outputs": {},
            "statistics": {},
            "errors": []
        }

        try:
            logger.info("\n[STEP 1/6] Loading data...")
            self._load_all_data()

            logger.info("\n[STEP 2/6] Analyzing terrain...")
            terrain_summary = self._analyze_terrain()
            results["statistics"]["terrain"] = terrain_summary

            logger.info("\n[STEP 3/6] Processing soil data...")
            soil_rasters = self._process_soil_data()

            logger.info("\n[STEP 4/6] Running rain simulations...")
            sim_summary = self._run_simulations(soil_rasters)
            results["statistics"]["simulation"] = sim_summary

            logger.info("\n[STEP 5/6] Generating drainage recommendations...")
            drainage_summary = self._generate_drainage_plan()
            results["statistics"]["drainage"] = drainage_summary

            logger.info("\n[STEP 6/6] Creating outputs...")
            output_paths = self._create_outputs(terrain_summary, sim_summary)
            results["outputs"] = output_paths

        except Exception as e:
            logger.error(f"Analysis failed: {e}", exc_info=True)
            results["status"] = "failed"
            results["errors"].append(str(e))

        elapsed = datetime.now() - start_time
        logger.info("=" * 60)
        logger.info(f"ANALYSIS COMPLETE - Elapsed time: {elapsed}")
        logger.info(f"Status: {results['status']}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info("=" * 60)

        return results

    def _load_all_data(self):
        logger.info("  Loading festival layout...")
        self.festival_zones = self.data_loader.load_festival_layout()
        logger.info(f"    Loaded {len(self.festival_zones)} zones")

        fest_bounds = self.festival_zones.total_bounds
        logger.info(
            f"    Festival bounds: E {fest_bounds[0]:.0f}-{fest_bounds[2]:.0f}, N {fest_bounds[1]:.0f}-{fest_bounds[3]:.0f}")

        buffer_m = 200
        bounds = (
            fest_bounds[0] - buffer_m,
            fest_bounds[1] - buffer_m,
            fest_bounds[2] + buffer_m,
            fest_bounds[3] + buffer_m
        )
        logger.info(
            f"    Bounds with {buffer_m}m buffer: E {bounds[0]:.0f}-{bounds[2]:.0f}, N {bounds[1]:.0f}-{bounds[3]:.0f}")

        logger.info("  Loading DTM...")
        self.elevation, self.metadata = self._load_dtm_improved(bounds)
        logger.info(f"    DTM shape: {self.elevation.shape}")
        logger.info(f"    Resolution: {self.metadata.get('resolution', 'N/A')}m")
        logger.info(f"    DTM bounds: E {self.metadata['bounds'][0]:.0f}-{self.metadata['bounds'][2]:.0f}, "
                    f"N {self.metadata['bounds'][1]:.0f}-{self.metadata['bounds'][3]:.0f}")

        dtm_area_ha = (self.elevation.shape[0] * self.elevation.shape[1] * self.metadata['resolution'] ** 2) / 10000
        logger.info(f"    DTM area: {dtm_area_ha:.1f} ha")

        logger.info("  Loading soil data...")
        self.soil_data = self.data_loader.load_soil_data(bounds=bounds)
        logger.info(f"    Loaded {len(self.soil_data)} soil polygons")

    def _load_dtm_improved(self, bounds):
        """Loads all tiles that intersect bounds and merges them."""
        from shapely.geometry import box
        from rasterio.merge import merge
        import rasterio

        tiles = self.data_loader.list_dtm_tiles()
        if not tiles:
            raise FileNotFoundError("No DTM tiles found")

        logger.info(f"    Found {len(tiles)} total DTM tiles")

        bbox = box(*bounds)
        overlapping_tiles = []

        for tile_path in tiles:
            with rasterio.open(tile_path) as src:
                tile_bounds = src.bounds
                tile_box = box(tile_bounds.left, tile_bounds.bottom,
                               tile_bounds.right, tile_bounds.top)
                if tile_box.intersects(bbox):
                    overlapping_tiles.append(tile_path)

        logger.info(f"    {len(overlapping_tiles)} tiles overlap the festival area")

        if not overlapping_tiles:
            raise ValueError("No DTM tiles overlap the festival bounds!")

        for t in overlapping_tiles:
            logger.info(f"      Using: {t.name}")

        src_files = [rasterio.open(t) for t in overlapping_tiles]

        try:
            mosaic, transform = merge(src_files)
            elevation = mosaic[0]

            height, width = elevation.shape
            merged_bounds = (
                transform[2],
                transform[5] + height * transform[4],
                transform[2] + width * transform[0],
                transform[5]
            )

            logger.info(f"    Merged DTM: {elevation.shape[0]}x{elevation.shape[1]} pixels")
            logger.info(f"    Native resolution: {abs(transform[0]):.2f}m")

            target_res = SIM_PARAMS.analysis_resolution_m
            native_res = abs(transform[0])

            if target_res and target_res != native_res:
                logger.info(f"    Resampling from {native_res}m to {target_res}m...")
                from scipy.ndimage import zoom

                scale = native_res / target_res
                elevation = zoom(elevation, scale, order=1)

                transform = rasterio.Affine(
                    target_res, 0, transform[2],
                    0, -target_res, transform[5]
                )

                height, width = elevation.shape
                merged_bounds = (
                    transform[2],
                    transform[5] + height * transform[4],
                    transform[2] + width * transform[0],
                    transform[5]
                )

                logger.info(f"    Resampled to: {elevation.shape[0]}x{elevation.shape[1]} pixels")

            metadata = {
                "transform": transform,
                "crs": CRS_UTM32,
                "shape": elevation.shape,
                "resolution": abs(transform[0]),
                "bounds": merged_bounds
            }

            return elevation, metadata

        finally:
            for src in src_files:
                src.close()

    def _analyze_terrain(self) -> dict:
        self.terrain_analyzer = TerrainAnalyzer(
            elevation=self.elevation,
            resolution=self.metadata['resolution']
        )

        slope = self.terrain_analyzer.compute_slope()
        self.terrain_analyzer.compute_aspect()
        flow_dir = self.terrain_analyzer.compute_flow_direction()
        flow_acc = self.terrain_analyzer.compute_flow_accumulation()
        twi = self.terrain_analyzer.compute_twi()

        summary = self.terrain_analyzer.get_terrain_summary()

        depressions = self.terrain_analyzer.identify_depressions()
        num_depressions = len(np.unique(depressions)) - 1
        summary["depressions"] = num_depressions

        logger.info(f"    Terrain summary: mean slope = {summary['slope']['mean']:.2f}°")
        logger.info(f"    Identified {num_depressions} natural depressions")

        return summary

    def _process_soil_data(self) -> dict:
        soil_properties = SOIL

        shape = self.elevation.shape
        transform = self.metadata['transform']

        infiltration_raster = np.ones(shape) * 0.5
        mud_raster = np.ones(shape) * 0.5

        if len(self.soil_data) > 0:
            logger.info("    Rasterizing soil properties...")

            for idx, row in self.soil_data.iterrows():
                soil_code = row.get('soil_code', 'X')
                props = soil_properties.get_properties(soil_code)

                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue

                try:
                    mask = rasterize(
                        [(geom, 1)],
                        out_shape=shape,
                        transform=transform,
                        fill=0,
                        dtype=np.uint8
                    )

                    infiltration_raster[mask == 1] = props['infiltration_rate']
                    mud_raster[mask == 1] = props['mud_susceptibility']
                except Exception as e:
                    logger.warning(f"    Could not rasterize soil {soil_code}: {e}")

        logger.info(f"    Infiltration range: {infiltration_raster.min():.2f} - {infiltration_raster.max():.2f}")
        logger.info(f"    Mud susceptibility range: {mud_raster.min():.2f} - {mud_raster.max():.2f}")

        return {
            "infiltration": infiltration_raster,
            "mud_susceptibility": mud_raster
        }

    def _run_simulations(self, soil_rasters: dict) -> dict:
        simulator = RainSimulator(
            elevation=self.elevation,
            resolution=self.metadata['resolution'],
            flow_direction=self.terrain_analyzer.compute_flow_direction(),
            flow_accumulation=self.terrain_analyzer.compute_flow_accumulation(),
            slope=self.terrain_analyzer.compute_slope(),
            soil_infiltration=soil_rasters['infiltration'],
            soil_mud_susceptibility=soil_rasters['mud_susceptibility']
        )

        self.simulation_results = simulator.run_scenario_suite()

        analyzer = MultiScenarioAnalyzer(self.simulation_results)
        summary = analyzer.generate_summary_report()

        weighted_flood, weighted_mud = analyzer.compute_probability_weighted_risk()

        self.weighted_flood_risk = weighted_flood
        self.weighted_mud_risk = weighted_mud

        logger.info(f"    Ran {len(self.simulation_results)} scenarios")
        logger.info(f"    Worst case mean flood risk: {summary['combined']['worst_case_flood_risk_mean']:.3f}")

        return summary

    def _generate_drainage_plan(self) -> dict:
        extreme_result = self.simulation_results.get('extreme') or list(self.simulation_results.values())[-1]

        optimizer = DrainageOptimizer(
            elevation=self.elevation,
            resolution=self.metadata['resolution'],
            transform=self.metadata['transform'],
            flow_direction=self.terrain_analyzer.compute_flow_direction(),
            flow_accumulation=self.terrain_analyzer.compute_flow_accumulation(),
            slope=self.terrain_analyzer.compute_slope(),
            flood_risk=extreme_result.flood_risk,
            mud_risk=extreme_result.mud_risk,
            festival_zones=self.festival_zones
        )

        self.drainage_plan = optimizer.optimize_drainage_plan(
            max_cost_index=150,
            min_priority=0.25
        )

        drainage_path = self.output_dir / 'drainage_plan.geojson'
        optimizer.export_plan(self.drainage_plan, str(drainage_path))

        logger.info(f"    Generated {len(self.drainage_plan.features)} drainage features")
        logger.info(f"    Total cost index: {self.drainage_plan.total_cost_index:.1f}")

        return {
            "num_features": len(self.drainage_plan.features),
            "total_cost_index": self.drainage_plan.total_cost_index,
            "protected_area_ha": self.drainage_plan.protected_area_m2 / 10000,
            "risk_reduction_estimate": self.drainage_plan.overall_risk_reduction
        }

    def _create_outputs(self, terrain_summary: dict, sim_summary: dict) -> dict:
        output_paths = {}

        extreme_result = self.simulation_results.get('extreme') or list(self.simulation_results.values())[-1]

        logger.info("    Creating festival zones overview...")
        path = self.enhanced_viz.plot_festival_zones_overview(
            festival_zones=self.festival_zones,
            elevation=self.elevation,
            transform=self.metadata['transform'],
            title="Roskilde Festival 2026 - Zone Layout"
        )
        output_paths['festival_overview'] = path

        logger.info("    Computing zone statistics (before)...")
        zone_stats_before = compute_zone_stats_with_risk(
            festival_zones=self.festival_zones,
            flood_risk=extreme_result.flood_risk,
            mud_risk=extreme_result.mud_risk,
            transform=self.metadata['transform']
        )

        logger.info("    Creating zone risk map...")
        path = self.enhanced_viz.plot_zone_risk_map(
            festival_zones=self.festival_zones,
            zone_stats=zone_stats_before,
            flood_risk=extreme_result.flood_risk,
            mud_risk=extreme_result.mud_risk,
            transform=self.metadata['transform'],
            title="Risk Assessment by Festival Zone - Extreme Scenario"
        )
        output_paths['zone_risk_map'] = path

        logger.info("    Simulating post-intervention risk...")
        flood_risk_after, mud_risk_after = simulate_post_intervention_risk(
            flood_risk_before=extreme_result.flood_risk,
            mud_risk_before=extreme_result.mud_risk,
            drainage_plan=self.drainage_plan,
            effectiveness_factor=0.35
        )

        zone_stats_after = compute_zone_stats_with_risk(
            festival_zones=self.festival_zones,
            flood_risk=flood_risk_after,
            mud_risk=mud_risk_after,
            transform=self.metadata['transform']
        )

        logger.info("    Creating before/after comparison...")
        drainage_gdf = self.drainage_plan.to_geodataframe()
        path = self.enhanced_viz.plot_before_after_comparison(
            flood_risk_before=extreme_result.flood_risk,
            mud_risk_before=extreme_result.mud_risk,
            flood_risk_after=flood_risk_after,
            mud_risk_after=mud_risk_after,
            festival_zones=self.festival_zones,
            drainage_gdf=drainage_gdf,
            transform=self.metadata['transform'],
            zone_stats_before=zone_stats_before,
            zone_stats_after=zone_stats_after
        )
        output_paths['before_after'] = path

        logger.info("    Creating zone comparison table...")
        path = self.enhanced_viz.plot_zone_comparison_table(
            zone_stats_before=zone_stats_before,
            zone_stats_after=zone_stats_after,
            title="Zone-by-Zone Risk Reduction Analysis"
        )
        output_paths['zone_comparison_table'] = path

        stats_before = {
            'mean_flood_risk': float(np.nanmean(extreme_result.flood_risk)),
            'mean_mud_risk': float(np.nanmean(extreme_result.mud_risk)),
            'high_risk_pct': float(100 * np.nanmean(
                (extreme_result.flood_risk > 0.6) | (extreme_result.mud_risk > 0.6)
            )),
            'num_zones': len(zone_stats_before)
        }

        stats_after = {
            'mean_flood_risk': float(np.nanmean(flood_risk_after)),
            'mean_mud_risk': float(np.nanmean(mud_risk_after)),
            'high_risk_pct': float(100 * np.nanmean(
                (flood_risk_after > 0.6) | (mud_risk_after > 0.6)
            )),
            'num_zones': len(zone_stats_after)
        }

        logger.info("    Creating pitch summary...")
        path = self.enhanced_viz.plot_pitch_summary(
            stats_before=stats_before,
            stats_after=stats_after,
            drainage_plan=self.drainage_plan
        )
        output_paths['pitch_summary'] = path

        logger.info("    Creating terrain overview...")
        path = self.visualizer.plot_terrain_overview(
            elevation=self.elevation,
            slope=self.terrain_analyzer.compute_slope(),
            flow_acc=self.terrain_analyzer.compute_flow_accumulation(),
            transform=self.metadata['transform'],
            festival_zones=self.festival_zones
        )
        output_paths['terrain_overview'] = path

        logger.info("    Creating scenario comparison...")
        path = self.visualizer.plot_scenario_comparison(
            sim_summary['scenarios'],
            metric='mean_flood_risk'
        )
        output_paths['scenario_comparison'] = path

        path = self.visualizer.plot_zone_risk_summary(zone_stats_before)
        output_paths['zone_risk_summary'] = path

        logger.info("    Creating drainage plan visualization...")
        combined_risk = np.nanmean([extreme_result.flood_risk, extreme_result.mud_risk], axis=0)
        path = self.visualizer.plot_drainage_plan(
            elevation=self.elevation,
            combined_risk=combined_risk,
            drainage_gdf=drainage_gdf,
            festival_zones=self.festival_zones,
            transform=self.metadata['transform']
        )
        output_paths['drainage_plan'] = path

        logger.info("    Generating NABC pitch report...")
        path = self.pitch_gen.generate_pitch_report(
            stats_before=stats_before,
            stats_after=stats_after,
            zone_stats_before=zone_stats_before,
            zone_stats_after=zone_stats_after,
            drainage_plan=self.drainage_plan,
            image_paths=output_paths
        )
        output_paths['pitch_report'] = path

        logger.info("    Generating pitch script...")
        path = self.pitch_gen.generate_3min_pitch_script(
            stats_before=stats_before,
            stats_after=stats_after,
            drainage_plan=self.drainage_plan
        )
        output_paths['pitch_script'] = path

        logger.info("    Generating HTML report...")
        image_paths = [v for v in output_paths.values() if str(v).endswith('.png')]
        path = self.report_gen.generate_full_report(
            terrain_summary=terrain_summary,
            simulation_summary=sim_summary,
            zone_stats=zone_stats_before,
            drainage_plan=self.drainage_plan,
            image_paths=image_paths
        )
        output_paths['html_report'] = path

        logger.info("    Generating JSON summary...")
        path = self.report_gen.generate_json_summary(
            terrain_summary=terrain_summary,
            simulation_summary=sim_summary,
            zone_stats=zone_stats_before,
            drainage_plan=self.drainage_plan
        )
        output_paths['json_summary'] = path

        logger.info("    Exporting risk rasters...")
        self._export_rasters(extreme_result)
        output_paths['flood_risk_tif'] = str(self.output_dir / 'flood_risk.tif')
        output_paths['mud_risk_tif'] = str(self.output_dir / 'mud_risk.tif')

        self._export_after_rasters(flood_risk_after, mud_risk_after)
        output_paths['flood_risk_after_tif'] = str(self.output_dir / 'flood_risk_after.tif')
        output_paths['mud_risk_after_tif'] = str(self.output_dir / 'mud_risk_after.tif')

        return output_paths

    def _export_after_rasters(self, flood_risk_after: np.ndarray, mud_risk_after: np.ndarray):
        profile = {
            'driver': 'GTiff',
            'dtype': 'float32',
            'width': self.elevation.shape[1],
            'height': self.elevation.shape[0],
            'count': 1,
            'crs': CRS_UTM32,
            'transform': self.metadata['transform'],
            'compress': 'lzw'
        }

        flood_path = self.output_dir / 'flood_risk_after.tif'
        with rasterio.open(flood_path, 'w', **profile) as dst:
            dst.write(flood_risk_after.astype('float32'), 1)

        mud_path = self.output_dir / 'mud_risk_after.tif'
        with rasterio.open(mud_path, 'w', **profile) as dst:
            dst.write(mud_risk_after.astype('float32'), 1)

    def _compute_zone_statistics(self, sim_result) -> list:
        zone_stats = []

        for idx, row in self.festival_zones.iterrows():
            zone_name = row.get('name', f'Zone_{idx}')
            zone_type = row.get('zone_type', 'unknown')
            geom = row.geometry

            try:
                mask = rasterize(
                    [(geom, 1)],
                    out_shape=self.elevation.shape,
                    transform=self.metadata['transform'],
                    fill=0,
                    dtype=np.uint8
                )

                zone_mask = mask == 1

                if np.sum(zone_mask) > 0:
                    stats = {
                        "name": zone_name,
                        "zone_type": zone_type,
                        "area_ha": float(row.get('area_ha', geom.area / 10000)),
                        "mean_flood_risk": float(np.nanmean(sim_result.flood_risk[zone_mask])),
                        "max_flood_risk": float(np.nanmax(sim_result.flood_risk[zone_mask])),
                        "mean_mud_risk": float(np.nanmean(sim_result.mud_risk[zone_mask])),
                        "max_mud_risk": float(np.nanmax(sim_result.mud_risk[zone_mask])),
                        "mean_max_depth_m": float(np.nanmean(sim_result.max_water_depth[zone_mask])),
                    }
                    zone_stats.append(stats)
            except Exception as e:
                logger.warning(f"    Could not compute stats for zone {zone_name}: {e}")

        zone_stats.sort(
            key=lambda z: z['mean_flood_risk'] + z['mean_mud_risk'],
            reverse=True
        )

        return zone_stats

    def _export_rasters(self, sim_result):
        profile = {
            'driver': 'GTiff',
            'dtype': 'float32',
            'width': self.elevation.shape[1],
            'height': self.elevation.shape[0],
            'count': 1,
            'crs': CRS_UTM32,
            'transform': self.metadata['transform'],
            'compress': 'lzw'
        }

        flood_path = self.output_dir / 'flood_risk.tif'
        with rasterio.open(flood_path, 'w', **profile) as dst:
            dst.write(sim_result.flood_risk.astype('float32'), 1)

        mud_path = self.output_dir / 'mud_risk.tif'
        with rasterio.open(mud_path, 'w', **profile) as dst:
            dst.write(sim_result.mud_risk.astype('float32'), 1)

        logger.info(f"    Exported rasters to {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Roskilde Festival Climate Risk Analysis'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output directory for results'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    output_dir = Path(args.output) if args.output else None
    analysis = RoskildeClimateAnalysis(output_dir=output_dir)
    results = analysis.run_full_analysis()

    if results['status'] == 'success':
        print("\n Analysis completed successfully!")
        print(f" Outputs saved to: {analysis.output_dir}")
        print("\nKey files:")
        for name, path in results['outputs'].items():
            print(f"  - {name}: {path}")
    else:
        print("\n Analysis failed!")
        for error in results['errors']:
            print(f"  Error: {error}")
        sys.exit(1)


if __name__ == '__main__':
    main()
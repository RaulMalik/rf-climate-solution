"""
Visualization and Reporting Module
Creates maps, charts, and reports for the climate analysis.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
import json
from datetime import datetime

from config.settings import CRS_UTM32

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Visualizer:
    """Creates visualizations for climate risk analysis."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.risk_cmap = mcolors.LinearSegmentedColormap.from_list(
            'risk', ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
        )
        self.flood_cmap = mcolors.LinearSegmentedColormap.from_list(
            'flood', ['#ecf0f1', '#3498db', '#2980b9', '#1a5276', '#0b2545']
        )
        self.mud_cmap = mcolors.LinearSegmentedColormap.from_list(
            'mud', ['#f5f5dc', '#d4a574', '#a0522d', '#654321', '#3d2314']
        )
        self.terrain_cmap = plt.cm.terrain
        
        plt.rcParams['figure.dpi'] = 150
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.size'] = 10
    
    def plot_terrain_overview(
        self,
        elevation: np.ndarray,
        slope: np.ndarray,
        flow_acc: np.ndarray,
        transform: object,
        festival_zones: Optional[gpd.GeoDataFrame] = None,
        title: str = "Terrain Overview"
    ) -> str:
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        height, width = elevation.shape
        extent = [
            transform[2],
            transform[2] + width * transform[0],
            transform[5] + height * transform[4],
            transform[5]
        ]
        
        if festival_zones is not None:
            fest_bounds = festival_zones.total_bounds
            buffer = 100
            zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
            zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)
        else:
            zoom_xlim = (extent[0], extent[1])
            zoom_ylim = (extent[2], extent[3])
        
        ax1 = axes[0, 0]
        im1 = ax1.imshow(elevation, cmap=self.terrain_cmap, extent=extent, 
                        origin='upper', interpolation='bilinear')
        ax1.set_title('Elevation (m)', fontweight='bold')
        ax1.set_xlim(zoom_xlim)
        ax1.set_ylim(zoom_ylim)
        plt.colorbar(im1, ax=ax1, label='Meters', shrink=0.8)
        ax1.set_xlabel('Easting (m)')
        ax1.set_ylabel('Northing (m)')
        
        ax2 = axes[0, 1]
        im2 = ax2.imshow(slope, cmap='YlOrRd', extent=extent, origin='upper',
                        interpolation='bilinear', vmin=0, vmax=15)
        ax2.set_title('Slope (degrees)', fontweight='bold')
        ax2.set_xlim(zoom_xlim)
        ax2.set_ylim(zoom_ylim)
        plt.colorbar(im2, ax=ax2, label='Degrees', shrink=0.8)
        ax2.set_xlabel('Easting (m)')
        ax2.set_ylabel('Northing (m)')
        
        ax3 = axes[1, 0]
        log_acc = np.log10(flow_acc + 1)
        im3 = ax3.imshow(log_acc, cmap='Blues', extent=extent, origin='upper',
                        interpolation='bilinear')
        ax3.set_title('Flow Accumulation (log₁₀)', fontweight='bold')
        ax3.set_xlim(zoom_xlim)
        ax3.set_ylim(zoom_ylim)
        plt.colorbar(im3, ax=ax3, label='log₁₀(cells)', shrink=0.8)
        ax3.set_xlabel('Easting (m)')
        ax3.set_ylabel('Northing (m)')
        
        ax4 = axes[1, 1]
        hillshade = self._compute_hillshade(elevation)
        ax4.imshow(hillshade, cmap='gray', extent=extent, origin='upper',
                  interpolation='bilinear')
        
        if festival_zones is not None:
            self._overlay_zones_with_extent(ax4, festival_zones)
        
        ax4.set_title('Hillshade with Festival Zones', fontweight='bold')
        ax4.set_xlim(zoom_xlim)
        ax4.set_ylim(zoom_ylim)
        ax4.set_xlabel('Easting (m)')
        ax4.set_ylabel('Northing (m)')
        
        plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        output_path = self.output_dir / 'terrain_overview.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved terrain overview to {output_path}")
        return str(output_path)
    
    def _overlay_zones_with_extent(self, ax, zones: gpd.GeoDataFrame):
        zone_colors = plt.cm.Set3(np.linspace(0, 1, len(zones)))
        
        for idx, (_, row) in enumerate(zones.iterrows()):
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            
            color = zone_colors[idx % len(zone_colors)]
            
            if geom.geom_type == 'Polygon':
                x, y = geom.exterior.xy
                ax.fill(x, y, alpha=0.4, facecolor=color, edgecolor='black', linewidth=1.5)
            elif geom.geom_type == 'MultiPolygon':
                for poly in geom.geoms:
                    x, y = poly.exterior.xy
                    ax.fill(x, y, alpha=0.4, facecolor=color, edgecolor='black', linewidth=1.5)
    
    def plot_risk_maps(
        self,
        flood_risk: np.ndarray,
        mud_risk: np.ndarray,
        combined_risk: Optional[np.ndarray] = None,
        festival_zones: Optional[gpd.GeoDataFrame] = None,
        transform: object = None,
        scenario_name: str = "Combined"
    ) -> str:
        if combined_risk is None:
            combined_risk = np.nanmean([flood_risk, mud_risk], axis=0)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        ax1 = axes[0]
        im1 = ax1.imshow(flood_risk, cmap=self.flood_cmap, vmin=0, vmax=1, interpolation='bilinear')
        ax1.set_title('Flood Risk', fontweight='bold', fontsize=12)
        plt.colorbar(im1, ax=ax1, label='Risk Index (0-1)', shrink=0.8)
        ax1.axis('off')
        
        ax2 = axes[1]
        im2 = ax2.imshow(mud_risk, cmap=self.mud_cmap, vmin=0, vmax=1, interpolation='bilinear')
        ax2.set_title('Mud Risk', fontweight='bold', fontsize=12)
        plt.colorbar(im2, ax=ax2, label='Risk Index (0-1)', shrink=0.8)
        ax2.axis('off')
        
        ax3 = axes[2]
        im3 = ax3.imshow(combined_risk, cmap=self.risk_cmap, vmin=0, vmax=1, interpolation='bilinear')
        ax3.set_title('Combined Risk', fontweight='bold', fontsize=12)
        plt.colorbar(im3, ax=ax3, label='Risk Index (0-1)', shrink=0.8)
        ax3.axis('off')
        
        plt.suptitle(f'Risk Assessment - {scenario_name} Scenario', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / f'risk_maps_{scenario_name.lower().replace(" ", "_")}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved risk maps to {output_path}")
        return str(output_path)
    
    def plot_drainage_plan(
        self,
        elevation: np.ndarray,
        combined_risk: np.ndarray,
        drainage_gdf: gpd.GeoDataFrame,
        festival_zones: Optional[gpd.GeoDataFrame] = None,
        transform: object = None
    ) -> str:
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        height, width = elevation.shape
        extent = [
            transform[2],
            transform[2] + width * transform[0],
            transform[5] + height * transform[4],
            transform[5]
        ]
        
        if festival_zones is not None:
            fest_bounds = festival_zones.total_bounds
            buffer = 100
            zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
            zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)
        else:
            zoom_xlim = (extent[0], extent[1])
            zoom_ylim = (extent[2], extent[3])
        
        ax1 = axes[0]
        im1 = ax1.imshow(combined_risk, cmap=self.risk_cmap, vmin=0, vmax=1, alpha=0.8,
                        extent=extent, origin='upper')
        ax1.set_title('Risk Map with Proposed Drainage', fontweight='bold')
        
        colors = {
            'ditch': '#3498db',
            'interception_ditch': '#9b59b6',
            'retention_pond': '#27ae60',
            'drain_point': '#e74c3c'
        }
        
        for idx, row in drainage_gdf.iterrows():
            geom = row.geometry
            ftype = row.get('feature_type', 'other')
            color = colors.get(ftype, '#7f8c8d')
            
            if geom is None or geom.is_empty:
                continue
            
            if geom.geom_type == 'Point':
                ax1.plot(geom.x, geom.y, 'o', color=color, markersize=8, 
                        markeredgecolor='white', markeredgewidth=1.5)
            elif geom.geom_type == 'LineString':
                x, y = geom.xy
                ax1.plot(x, y, '-', color=color, linewidth=3, alpha=0.8)
            elif geom.geom_type == 'Polygon':
                x, y = geom.exterior.xy
                ax1.fill(x, y, color=color, alpha=0.5, edgecolor=color, linewidth=2)
        
        legend_elements = [
            Line2D([0], [0], color='#3498db', linewidth=3, label='Drainage Ditch'),
            Line2D([0], [0], color='#9b59b6', linewidth=3, label='Interception Ditch'),
            Patch(facecolor='#27ae60', alpha=0.5, edgecolor='#27ae60', label='Retention Pond'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c', markersize=10, label='Drain Point'),
        ]
        ax1.legend(handles=legend_elements, loc='upper right')
        ax1.set_xlim(zoom_xlim)
        ax1.set_ylim(zoom_ylim)
        ax1.set_xlabel('Easting (m)')
        ax1.set_ylabel('Northing (m)')
        plt.colorbar(im1, ax=ax1, label='Risk Index', shrink=0.8)
        
        ax2 = axes[1]
        hillshade = self._compute_hillshade(elevation)
        ax2.imshow(hillshade, cmap='gray', alpha=0.7, extent=extent, origin='upper')
        ax2.imshow(combined_risk, cmap=self.risk_cmap, vmin=0, vmax=1, alpha=0.4,
                  extent=extent, origin='upper')
        ax2.set_title('Terrain Context', fontweight='bold')
        ax2.set_xlim(zoom_xlim)
        ax2.set_ylim(zoom_ylim)
        ax2.set_xlabel('Easting (m)')
        ax2.set_ylabel('Northing (m)')
        
        plt.suptitle('Proposed Drainage Infrastructure', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / 'drainage_plan.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved drainage plan to {output_path}")
        return str(output_path)
    
    def plot_scenario_comparison(
        self,
        scenario_results: Dict,
        metric: str = 'mean_flood_risk'
    ) -> str:
        scenarios = list(scenario_results.keys())
        values = [scenario_results[s].get(metric, 0) for s in scenarios]
        
        colors = plt.cm.YlOrRd(np.linspace(0.2, 0.9, len(scenarios)))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(scenarios, values, color=colors, edgecolor='black', linewidth=1.2)
        
        ax.set_xlabel('Rain Scenario', fontweight='bold')
        ax.set_ylabel(metric.replace('_', ' ').title(), fontweight='bold')
        ax.set_title('Risk Comparison Across Rain Scenarios', fontweight='bold', fontsize=12)
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{val:.2f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylim(0, max(values) * 1.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        output_path = self.output_dir / 'scenario_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved scenario comparison to {output_path}")
        return str(output_path)
    
    def plot_zone_risk_summary(
        self,
        zone_stats: List[Dict],
        title: str = "Risk by Festival Zone"
    ) -> str:
        zones = [z['name'] for z in zone_stats]
        flood_risks = [z.get('mean_flood_risk', 0) for z in zone_stats]
        mud_risks = [z.get('mean_mud_risk', 0) for z in zone_stats]
        
        x = np.arange(len(zones))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width/2, flood_risks, width, label='Flood Risk', 
                      color='#3498db', edgecolor='black')
        bars2 = ax.bar(x + width/2, mud_risks, width, label='Mud Risk',
                      color='#a0522d', edgecolor='black')
        
        ax.set_ylabel('Risk Index (0-1)', fontweight='bold')
        ax.set_title(title, fontweight='bold', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(zones, rotation=45, ha='right')
        ax.legend()
        
        ax.axhline(y=0.6, color='red', linestyle='--', alpha=0.7, label='Critical Threshold')
        ax.set_ylim(0, 1)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        output_path = self.output_dir / 'zone_risk_summary.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved zone risk summary to {output_path}")
        return str(output_path)
    
    def _compute_hillshade(
        self, 
        elevation: np.ndarray, 
        azimuth: float = 315, 
        altitude: float = 45
    ) -> np.ndarray:
        az_rad = np.radians(360 - azimuth + 90)
        alt_rad = np.radians(altitude)
        
        dx = np.gradient(elevation, axis=1)
        dy = np.gradient(elevation, axis=0)
        
        slope = np.arctan(np.sqrt(dx**2 + dy**2))
        aspect = np.arctan2(-dx, dy)
        
        hillshade = np.sin(alt_rad) * np.cos(slope) + \
                   np.cos(alt_rad) * np.sin(slope) * np.cos(az_rad - aspect)
        
        return np.clip(hillshade, 0, 1)
    
    def _overlay_zones(
        self, 
        ax, 
        zones: gpd.GeoDataFrame, 
        transform, 
        shape: Tuple
    ):
        zone_colors = plt.cm.Set3(np.linspace(0, 1, len(zones)))
        
        for idx, (_, row) in enumerate(zones.iterrows()):
            geom = row.geometry
            if geom is None:
                continue
            
            if geom.geom_type == 'Polygon':
                coords = list(geom.exterior.coords)
            elif geom.geom_type == 'MultiPolygon':
                coords = list(list(geom.geoms)[0].exterior.coords)
            else:
                continue
            
            pixels = [self._coord_to_pixel(c[0], c[1], transform, shape) for c in coords]
            xs, ys = zip(*pixels)
            
            ax.fill(xs, ys, alpha=0.3, color=zone_colors[idx % len(zone_colors)])
            ax.plot(xs, ys, color=zone_colors[idx % len(zone_colors)], linewidth=2)
    
    def _coord_to_pixel(self, x: float, y: float, transform, shape: Tuple) -> Tuple[float, float]:
        if transform is None:
            return (x, y)
        
        col = (x - transform.c) / transform.a
        row = (y - transform.f) / transform.e
        
        col = max(0, min(shape[1] - 1, col))
        row = max(0, min(shape[0] - 1, row))
        
        return (col, row)


class ReportGenerator:
    """Generates text reports for the analysis."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def generate_full_report(
        self,
        terrain_summary: Dict,
        simulation_summary: Dict,
        zone_stats: List[Dict],
        drainage_plan: object,
        image_paths: List[str]
    ) -> str:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Roskilde Festival - Climate Risk Assessment Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #2c3e50, #3498db);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{ margin: 0; font-size: 28px; }}
        h2 {{
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        .metric {{
            display: inline-block;
            background: #ecf0f1;
            padding: 15px 25px;
            margin: 10px;
            border-radius: 8px;
            text-align: center;
        }}
        .metric-value {{
            font-size: 24px;
            font-weight: bold;
            color: #2c3e50;
        }}
        .metric-label {{
            font-size: 12px;
            color: #7f8c8d;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .risk-high {{ color: #e74c3c; font-weight: bold; }}
        .risk-medium {{ color: #f39c12; }}
        .risk-low {{ color: #27ae60; }}
        .recommendation {{
            background: #e8f6ff;
            padding: 15px;
            border-left: 4px solid #3498db;
            margin: 10px 0;
        }}
        img {{
            max-width: 100%;
            border-radius: 8px;
            margin: 10px 0;
        }}
        .image-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
        }}
        .footer {{
            text-align: center;
            color: #7f8c8d;
            padding: 20px;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🌧️ Roskilde Festival Climate Risk Assessment</h1>
        <p>Flood & Mud Risk Analysis with Drainage Recommendations</p>
        <p><small>Generated: {timestamp}</small></p>
    </div>
    
    <div class="section">
        <h2>📊 Executive Summary</h2>
        <div class="metric">
            <div class="metric-value">{terrain_summary.get('shape', [0,0])[0] * terrain_summary.get('shape', [0,0])[1] * terrain_summary.get('resolution_m', 1)**2 / 10000:.1f} ha</div>
            <div class="metric-label">Analysis Area</div>
        </div>
        <div class="metric">
            <div class="metric-value">{terrain_summary.get('resolution_m', 0):.1f} m</div>
            <div class="metric-label">Resolution</div>
        </div>
        <div class="metric">
            <div class="metric-value">{terrain_summary.get('slope', {}).get('mean', 0):.1f}°</div>
            <div class="metric-label">Mean Slope</div>
        </div>
        <div class="metric">
            <div class="metric-value">{len(zone_stats)}</div>
            <div class="metric-label">Festival Zones</div>
        </div>
    </div>
    
    <div class="section">
        <h2>🌡️ Terrain Analysis</h2>
        <table>
            <tr>
                <th>Parameter</th>
                <th>Minimum</th>
                <th>Maximum</th>
                <th>Mean</th>
            </tr>
            <tr>
                <td>Elevation (m)</td>
                <td>{terrain_summary.get('elevation', {}).get('min', 0):.2f}</td>
                <td>{terrain_summary.get('elevation', {}).get('max', 0):.2f}</td>
                <td>{terrain_summary.get('elevation', {}).get('mean', 0):.2f}</td>
            </tr>
            <tr>
                <td>Slope (degrees)</td>
                <td>{terrain_summary.get('slope', {}).get('min', 0):.2f}</td>
                <td>{terrain_summary.get('slope', {}).get('max', 0):.2f}</td>
                <td>{terrain_summary.get('slope', {}).get('mean', 0):.2f}</td>
            </tr>
            <tr>
                <td>TWI</td>
                <td>{terrain_summary.get('twi', {}).get('min', 0):.2f}</td>
                <td>{terrain_summary.get('twi', {}).get('max', 0):.2f}</td>
                <td>{terrain_summary.get('twi', {}).get('mean', 0):.2f}</td>
            </tr>
        </table>
    </div>
    
    <div class="section">
        <h2>🌧️ Rain Simulation Results</h2>
        <table>
            <tr>
                <th>Scenario</th>
                <th>Intensity (mm/hr)</th>
                <th>Total Rain (mm)</th>
                <th>Max Depth (m)</th>
                <th>Mean Flood Risk</th>
                <th>Mean Mud Risk</th>
            </tr>
"""
        
        for name, data in simulation_summary.get('scenarios', {}).items():
            flood_class = 'risk-high' if data.get('mean_flood_risk', 0) > 0.6 else \
                         ('risk-medium' if data.get('mean_flood_risk', 0) > 0.3 else 'risk-low')
            
            html += f"""
            <tr>
                <td><strong>{name.title()}</strong></td>
                <td>{data.get('rain_intensity_mm_hr', 0):.1f}</td>
                <td>{data.get('total_rain_mm', 0):.1f}</td>
                <td>{data.get('max_water_depth_m', 0):.3f}</td>
                <td class="{flood_class}">{data.get('mean_flood_risk', 0):.2f}</td>
                <td>{data.get('mean_mud_risk', 0):.2f}</td>
            </tr>
"""
        
        html += """
        </table>
    </div>
    
    <div class="section">
        <h2>📍 Zone Risk Analysis</h2>
        <table>
            <tr>
                <th>Zone Name</th>
                <th>Type</th>
                <th>Area (ha)</th>
                <th>Flood Risk</th>
                <th>Mud Risk</th>
                <th>Status</th>
            </tr>
"""
        
        for zone in zone_stats:
            flood_risk = zone.get('mean_flood_risk', 0)
            mud_risk = zone.get('mean_mud_risk', 0)
            
            if flood_risk > 0.6 or mud_risk > 0.6:
                status = '⚠️ Critical'
                status_class = 'risk-high'
            elif flood_risk > 0.3 or mud_risk > 0.3:
                status = '⚡ Moderate'
                status_class = 'risk-medium'
            else:
                status = '✅ Low'
                status_class = 'risk-low'
            
            html += f"""
            <tr>
                <td><strong>{zone.get('name', 'Unknown')}</strong></td>
                <td>{zone.get('zone_type', '-')}</td>
                <td>{zone.get('area_ha', 0):.2f}</td>
                <td>{flood_risk:.2f}</td>
                <td>{mud_risk:.2f}</td>
                <td class="{status_class}">{status}</td>
            </tr>
"""
        
        html += f"""
        </table>
    </div>
    
    <div class="section">
        <h2>🔧 Drainage Recommendations</h2>
        <div class="metric">
            <div class="metric-value">{len(drainage_plan.features) if hasattr(drainage_plan, 'features') else 0}</div>
            <div class="metric-label">Proposed Features</div>
        </div>
        <div class="metric">
            <div class="metric-value">{drainage_plan.total_cost_index if hasattr(drainage_plan, 'total_cost_index') else 0:.1f}</div>
            <div class="metric-label">Cost Index</div>
        </div>
        <div class="metric">
            <div class="metric-value">{drainage_plan.protected_area_m2/10000 if hasattr(drainage_plan, 'protected_area_m2') else 0:.1f} ha</div>
            <div class="metric-label">Protected Area</div>
        </div>
        
        <h3>Key Recommendations:</h3>
"""
        
        if hasattr(drainage_plan, 'recommendations'):
            for rec in drainage_plan.recommendations:
                html += f'<div class="recommendation">{rec}</div>\n'
        
        html += """
    </div>
    
    <div class="section">
        <h2>📸 Analysis Maps</h2>
        <div class="image-grid">
"""
        
        for img_path in image_paths:
            img_name = Path(img_path).stem.replace('_', ' ').title()
            html += f"""
            <div>
                <img src="{Path(img_path).name}" alt="{img_name}">
                <p><em>{img_name}</em></p>
            </div>
"""
        
        html += """
        </div>
    </div>
    
    <div class="footer">
        <p>Generated by Roskilde Festival Climate Analysis System</p>
        <p>© 2026 Climate-Robust Festival Infrastructure Project</p>
    </div>
</body>
</html>
"""
        
        output_path = self.output_dir / 'climate_risk_report.html'
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        logger.info(f"Generated report: {output_path}")
        return str(output_path)
    
    def generate_json_summary(
        self,
        terrain_summary: Dict,
        simulation_summary: Dict,
        zone_stats: List[Dict],
        drainage_plan: object
    ) -> str:
        summary = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "version": "1.0",
                "system": "Roskilde Climate Analysis"
            },
            "terrain": terrain_summary,
            "simulation": simulation_summary,
            "zones": zone_stats,
            "drainage": {
                "num_features": len(drainage_plan.features) if hasattr(drainage_plan, 'features') else 0,
                "total_cost_index": drainage_plan.total_cost_index if hasattr(drainage_plan, 'total_cost_index') else 0,
                "protected_area_m2": drainage_plan.protected_area_m2 if hasattr(drainage_plan, 'protected_area_m2') else 0,
                "recommendations": drainage_plan.recommendations if hasattr(drainage_plan, 'recommendations') else [],
            }
        }
        
        output_path = self.output_dir / 'analysis_summary.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Generated JSON summary: {output_path}")
        return str(output_path)
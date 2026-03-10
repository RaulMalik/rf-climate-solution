"""
Budget Visualization Module
Creates visualizations for budget-constrained optimization results.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import geopandas as gpd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_budget_comparison(
        results: Dict[float, 'BudgetOptimizationResult'],
        output_path: Optional[Path] = None
) -> str:
    """
    Create visualization comparing different budget levels.

    Args:
        results: Dict mapping budget to optimization result
        output_path: Path to save figure

    Returns:
        Path to saved figure
    """
    budgets = sorted(results.keys())
    n_budgets = len(budgets)

    # Extract metrics
    features_count = [len(results[b].selected_features) for b in budgets]
    flood_reduction = [results[b].flood_risk_reduction * 100 for b in budgets]
    mud_reduction = [results[b].mud_risk_reduction * 100 for b in budgets]
    utilization = [results[b].budget_utilization * 100 for b in budgets]

    # Feature breakdown
    basins = [results[b].retention_basins for b in budgets]
    ditches = [results[b].drainage_ditches for b in budgets]
    interception = [results[b].interception_ditches for b in budgets]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    budget_labels = [f'{b / 1e6:.1f}M' for b in budgets]
    x = np.arange(n_budgets)

    # === Plot 1: Risk Reduction ===
    ax1 = axes[0, 0]
    width = 0.35
    ax1.bar(x - width / 2, flood_reduction, width, label='Flood Risk', color='#3498db')
    ax1.bar(x + width / 2, mud_reduction, width, label='Mud Risk', color='#8B4513')
    ax1.set_xlabel('Budget (DKK)')
    ax1.set_ylabel('Risk Reduction (%)')
    ax1.set_title('Risk Reduction by Budget Level', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(budget_labels)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # === Plot 2: Feature Count ===
    ax2 = axes[0, 1]
    ax2.bar(x, features_count, color='#27ae60', edgecolor='black')
    ax2.set_xlabel('Budget (DKK)')
    ax2.set_ylabel('Number of Features')
    ax2.set_title('Infrastructure Features by Budget', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(budget_labels)
    ax2.grid(axis='y', alpha=0.3)

    for i, v in enumerate(features_count):
        ax2.text(i, v + 1, str(v), ha='center', fontweight='bold')

    # === Plot 3: Feature Type Breakdown ===
    ax3 = axes[1, 0]
    bottom = np.zeros(n_budgets)

    ax3.bar(x, basins, label='Retention Basins', color='#27ae60', bottom=bottom)
    bottom += basins
    ax3.bar(x, ditches, label='Drainage Ditches', color='#3498db', bottom=bottom)
    bottom += ditches
    ax3.bar(x, interception, label='Interception Ditches', color='#9b59b6', bottom=bottom)

    ax3.set_xlabel('Budget (DKK)')
    ax3.set_ylabel('Number of Features')
    ax3.set_title('Feature Type Breakdown', fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(budget_labels)
    ax3.legend(loc='upper left')
    ax3.grid(axis='y', alpha=0.3)

    # === Plot 4: Cost Efficiency ===
    ax4 = axes[1, 1]

    # Calculate cost per % risk reduction
    costs = [b for b in budgets]
    efficiency = [(flood_reduction[i] + mud_reduction[i]) / (costs[i] / 1e6)
                  if (flood_reduction[i] + mud_reduction[i]) > 0 else 0
                  for i in range(n_budgets)]

    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, n_budgets))
    ax4.bar(x, efficiency, color=colors, edgecolor='black')
    ax4.set_xlabel('Budget (DKK)')
    ax4.set_ylabel('Risk Reduction (%) per Million DKK')
    ax4.set_title('Cost Efficiency', fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(budget_labels)
    ax4.grid(axis='y', alpha=0.3)

    plt.suptitle('Budget-Constrained Optimization Analysis',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved budget comparison to {output_path}")
        plt.close()
        return str(output_path)
    else:
        plt.show()
        return ""


def plot_budget_drainage_plan(
        result: 'BudgetOptimizationResult',
        elevation: np.ndarray,
        flood_risk: np.ndarray,
        transform: object,
        festival_zones: gpd.GeoDataFrame,
        output_path: Optional[Path] = None
) -> str:
    """
    Visualize the selected drainage infrastructure for a specific budget.

    Args:
        result: Budget optimization result
        elevation: Elevation raster
        flood_risk: Flood risk raster
        transform: Rasterio transform
        festival_zones: Festival zone boundaries
        output_path: Path to save figure

    Returns:
        Path to saved figure
    """
    from config.costs import format_budget

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    height, width = flood_risk.shape
    extent = [
        transform[2],
        transform[2] + width * transform[0],
        transform[5] + height * transform[4],
        transform[5]
    ]

    # Get festival bounds for zooming
    fest_bounds = festival_zones.total_bounds
    buffer = 100
    zoom_xlim = (fest_bounds[0] - buffer, fest_bounds[2] + buffer)
    zoom_ylim = (fest_bounds[1] - buffer, fest_bounds[3] + buffer)

    # === Left: Risk map with infrastructure ===
    ax1 = axes[0]

    risk_cmap = mcolors.LinearSegmentedColormap.from_list(
        'risk', ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
    )
    ax1.imshow(flood_risk, cmap=risk_cmap, vmin=0, vmax=1,
               extent=extent, origin='upper', alpha=0.8)

    for idx, row in festival_zones.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == 'Polygon':
            x, y = geom.exterior.xy
            ax1.plot(x, y, 'w-', linewidth=1.5, alpha=0.8)
        elif geom.geom_type == 'MultiPolygon':
            for poly in geom.geoms:
                x, y = poly.exterior.xy
                ax1.plot(x, y, 'w-', linewidth=1.5, alpha=0.8)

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
            ax1.plot(geom.x, geom.y, 'o', color=color, markersize=8,
                     markeredgecolor='white', markeredgewidth=1.5)
        elif geom.geom_type == 'LineString':
            x, y = geom.xy
            ax1.plot(x, y, '-', color=color, linewidth=3, alpha=0.9)
        elif geom.geom_type == 'Polygon':
            x, y = geom.exterior.xy
            ax1.fill(x, y, color=color, alpha=0.6, edgecolor=color, linewidth=2)

    ax1.set_xlim(zoom_xlim)
    ax1.set_ylim(zoom_ylim)
    ax1.set_xlabel('Easting (m)')
    ax1.set_ylabel('Northing (m)')
    ax1.set_title(f'Selected Infrastructure\nBudget: {format_budget(result.budget)}',
                  fontweight='bold')

    legend_elements = [
        Patch(facecolor='#27ae60', alpha=0.6, label=f'Retention Basins ({result.retention_basins})'),
        Line2D([0], [0], color='#3498db', linewidth=3, label=f'Drainage Ditches ({result.drainage_ditches})'),
        Line2D([0], [0], color='#9b59b6', linewidth=3, label=f'Interception Ditches ({result.interception_ditches})'),
    ]
    ax1.legend(handles=legend_elements, loc='upper right')

    # === Right: Summary statistics ===
    ax2 = axes[1]
    ax2.axis('off')

    summary_text = f"""
BUDGET OPTIMIZATION SUMMARY
{'=' * 40}

Budget:              {format_budget(result.budget)}
Total Cost:          {format_budget(result.total_cost)}
Remaining:           {format_budget(result.remaining_budget)}
Utilization:         {result.budget_utilization:.1%}

SELECTED INFRASTRUCTURE
{'─' * 40}
Retention Basins:    {result.retention_basins}
Drainage Ditches:    {result.drainage_ditches}
Interception Ditches: {result.interception_ditches}
─────────────────────────────────────────
TOTAL FEATURES:      {len(result.selected_features)}

PROJECTED IMPACT
{'─' * 40}
Flood Risk Reduction: {result.flood_risk_reduction:.1%}
Mud Risk Reduction:   {result.mud_risk_reduction:.1%}

{'=' * 40}
"""

    ax2.text(0.1, 0.95, summary_text, transform=ax2.transAxes,
             fontfamily='monospace', fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray'))

    plt.suptitle('Budget-Constrained Drainage Plan',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved budget drainage plan to {output_path}")
        plt.close()
        return str(output_path)
    else:
        plt.show()
        return ""


def plot_cost_benefit_scatter(
        candidates: List['CandidateFeature'],
        selected_ids: Optional[set] = None,
        output_path: Optional[Path] = None
) -> str:
    """
    Create scatter plot of cost vs benefit for all candidates.

    Args:
        candidates: List of candidate features
        selected_ids: Set of selected feature IDs
        output_path: Path to save figure

    Returns:
        Path to saved figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Separate by type and selection
    type_colors = {
        'retention_basin': '#27ae60',
        'ditch': '#3498db',
        'interception_ditch': '#9b59b6',
        'drain_point': '#e74c3c'
    }

    for ftype, color in type_colors.items():
        type_candidates = [c for c in candidates if c.feature_type == ftype]

        if not type_candidates:
            continue

        costs = [c.estimated_cost / 1000 for c in type_candidates]  # in thousands
        benefits = [c.estimated_benefit for c in type_candidates]

        if selected_ids:
            selected = [c.feature_id in selected_ids for c in type_candidates]

            sel_costs = [c for c, s in zip(costs, selected) if s]
            sel_benefits = [b for b, s in zip(benefits, selected) if s]

            unsel_costs = [c for c, s in zip(costs, selected) if not s]
            unsel_benefits = [b for b, s in zip(benefits, selected) if not s]

            ax.scatter(unsel_costs, unsel_benefits, c=color, alpha=0.3, s=50,
                       label=f'{ftype.replace("_", " ").title()} (rejected)')
            ax.scatter(sel_costs, sel_benefits, c=color, alpha=1.0, s=100,
                       marker='*', edgecolors='black', linewidths=0.5,
                       label=f'{ftype.replace("_", " ").title()} (selected)')
        else:
            ax.scatter(costs, benefits, c=color, alpha=0.6, s=50,
                       label=ftype.replace('_', ' ').title())

    ax.set_xlabel('Estimated Cost (thousands DKK)', fontsize=12)
    ax.set_ylabel('Benefit Score', fontsize=12)
    ax.set_title('Cost-Benefit Analysis of Candidate Features', fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    ax.grid(True, alpha=0.3)

    # Add diagonal lines showing benefit/cost ratios
    max_cost = max(c.estimated_cost for c in candidates) / 1000
    for ratio in [0.1, 0.2, 0.5, 1.0]:
        ax.plot([0, max_cost], [0, max_cost * ratio * 1000],
                '--', color='gray', alpha=0.3)
        ax.text(max_cost * 0.9, max_cost * ratio * 1000 * 0.9,
                f'BCR={ratio}', fontsize=8, color='gray')

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved cost-benefit scatter to {output_path}")
        plt.close()
        return str(output_path)
    else:
        plt.show()
        return ""
"""
Budget-Constrained Drainage Optimizer
Maximizes risk reduction within a given budget using cost-benefit analysis.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, box
from shapely.ops import unary_union
import json

from config.costs import (
    InfrastructureCosts, FeatureBenefit,
    DEFAULT_COSTS, DEFAULT_BENEFITS,
    estimate_feature_cost, format_budget
)
from config.settings import CRS_UTM32

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CandidateFeature:
    """A potential infrastructure feature with cost-benefit analysis."""

    feature_id: int
    feature_type: str
    geometry: object

    length_m: float = 0.0
    area_m2: float = 0.0

    upstream_cells: int = 0
    mean_slope: float = 0.0
    elevation: float = 0.0

    local_flood_risk: float = 0.0
    local_mud_risk: float = 0.0
    zone_name: str = ""
    zone_priority: float = 1.0

    estimated_cost: float = 0.0
    estimated_benefit: float = 0.0
    benefit_cost_ratio: float = 0.0

    selected: bool = False

    def to_dict(self) -> dict:
        return {
            'feature_id': self.feature_id,
            'feature_type': self.feature_type,
            'length_m': self.length_m,
            'area_m2': self.area_m2,
            'estimated_cost': self.estimated_cost,
            'estimated_benefit': self.estimated_benefit,
            'benefit_cost_ratio': self.benefit_cost_ratio,
            'zone_name': self.zone_name,
            'selected': self.selected
        }


@dataclass
class BudgetOptimizationResult:
    """Results from budget-constrained optimization."""

    budget: float
    total_cost: float
    total_benefit: float

    selected_features: List[CandidateFeature] = field(default_factory=list)
    rejected_features: List[CandidateFeature] = field(default_factory=list)

    retention_basins: int = 0
    drainage_ditches: int = 0
    interception_ditches: int = 0
    drain_points: int = 0

    flood_risk_reduction: float = 0.0
    mud_risk_reduction: float = 0.0

    budget_utilization: float = 0.0
    remaining_budget: float = 0.0

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """Convert selected features to GeoDataFrame."""
        if not self.selected_features:
            return gpd.GeoDataFrame()

        records = []
        for f in self.selected_features:
            records.append({
                'feature_id': f.feature_id,
                'feature_type': f.feature_type,
                'cost_dkk': f.estimated_cost,
                'benefit': f.estimated_benefit,
                'bcr': f.benefit_cost_ratio,
                'zone': f.zone_name,
                'geometry': f.geometry
            })

        return gpd.GeoDataFrame(records, crs=CRS_UTM32)

    def summary(self) -> str:
        """Generate text summary of results."""
        lines = [
            "=" * 60,
            "BUDGET OPTIMIZATION RESULTS",
            "=" * 60,
            f"Budget:              {format_budget(self.budget)}",
            f"Total Cost:          {format_budget(self.total_cost)}",
            f"Remaining:           {format_budget(self.remaining_budget)}",
            f"Utilization:         {self.budget_utilization:.1%}",
            "",
            "SELECTED INFRASTRUCTURE:",
            f"  Retention Basins:    {self.retention_basins}",
            f"  Drainage Ditches:    {self.drainage_ditches}",
            f"  Interception Ditches: {self.interception_ditches}",
            f"  Drain Points:        {self.drain_points}",
            f"  TOTAL FEATURES:      {len(self.selected_features)}",
            "",
            "PROJECTED RISK REDUCTION:",
            f"  Flood Risk:  -{self.flood_risk_reduction:.1%}",
            f"  Mud Risk:    -{self.mud_risk_reduction:.1%}",
            "=" * 60
        ]
        return "\n".join(lines)


class BudgetOptimizer:
    """
    Optimizes drainage infrastructure placement within a budget constraint.
    Uses cost-benefit analysis to maximize risk reduction per DKK spent.
    """

    def __init__(
            self,
            costs: InfrastructureCosts = DEFAULT_COSTS,
            benefits: FeatureBenefit = DEFAULT_BENEFITS
    ):
        self.costs = costs
        self.benefits = benefits
        self.candidates: List[CandidateFeature] = []

    def generate_candidates(
            self,
            elevation: np.ndarray,
            slope: np.ndarray,
            flow_acc: np.ndarray,
            flood_risk: np.ndarray,
            mud_risk: np.ndarray,
            transform: object,
            festival_zones: gpd.GeoDataFrame,
            zone_priorities: Optional[Dict[str, float]] = None
    ) -> List[CandidateFeature]:
        """
        Generate candidate infrastructure features from terrain analysis.

        Args:
            elevation: Elevation raster
            slope: Slope raster (degrees)
            flow_acc: Flow accumulation raster
            flood_risk: Flood risk raster (0-1)
            mud_risk: Mud risk raster (0-1)
            transform: Rasterio transform
            festival_zones: Festival zone polygons
            zone_priorities: Optional dict mapping zone names to priority (0-1)

        Returns:
            List of candidate features with costs and benefits calculated
        """
        logger.info("Generating candidate infrastructure features...")

        self.candidates = []
        feature_id = 0
        resolution = abs(transform[0])

        if zone_priorities is None:
            zone_priorities = self._default_zone_priorities(festival_zones)

        fest_bounds = festival_zones.total_bounds

        logger.info("  Identifying retention basin locations...")

        # Find high flow accumulation points (natural collection areas)
        flow_threshold = np.percentile(flow_acc[flow_acc > 0], 95)
        basin_candidates = flow_acc > flow_threshold

        # Also require relatively flat terrain for basins
        basin_candidates &= slope < 5.0

        from scipy.ndimage import maximum_filter, label
        local_max = (flow_acc == maximum_filter(flow_acc, size=50)) & basin_candidates

        labeled, num_features = label(local_max)

        for i in range(1, min(num_features + 1, 50)):  # Limit candidates
            mask = labeled == i
            if not np.any(mask):
                continue

            rows, cols = np.where(mask)
            center_row, center_col = int(np.mean(rows)), int(np.mean(cols))

            x = transform[2] + center_col * transform[0]
            y = transform[5] + center_row * transform[4]

            if not (fest_bounds[0] - 200 < x < fest_bounds[2] + 200 and
                    fest_bounds[1] - 200 < y < fest_bounds[3] + 200):
                continue

            upstream = flow_acc[center_row, center_col]
            area_m2 = min(2000, max(100, upstream * resolution * 0.1))

            radius = np.sqrt(area_m2 / np.pi)
            point = Point(x, y)
            basin_geom = point.buffer(radius)

            local_flood = self._sample_risk(flood_risk, center_row, center_col, 10)
            local_mud = self._sample_risk(mud_risk, center_row, center_col, 10)

            zone_name, zone_priority = self._get_zone_info(
                point, festival_zones, zone_priorities
            )

            cost = estimate_feature_cost(
                'retention_basin',
                area_m2=area_m2,
                costs=self.costs
            )

            benefit = self._calculate_basin_benefit(
                upstream, local_flood, local_mud, zone_priority, area_m2
            )

            candidate = CandidateFeature(
                feature_id=feature_id,
                feature_type='retention_basin',
                geometry=basin_geom,
                area_m2=area_m2,
                upstream_cells=int(upstream),
                mean_slope=float(slope[center_row, center_col]),
                elevation=float(elevation[center_row, center_col]),
                local_flood_risk=local_flood,
                local_mud_risk=local_mud,
                zone_name=zone_name,
                zone_priority=zone_priority,
                estimated_cost=cost,
                estimated_benefit=benefit,
                benefit_cost_ratio=benefit / cost if cost > 0 else 0
            )

            self.candidates.append(candidate)
            feature_id += 1

        logger.info(f"    Found {feature_id} retention basin candidates")

        logger.info("  Identifying drainage ditch locations...")

        # Follow high flow accumulation paths
        ditch_threshold = np.percentile(flow_acc[flow_acc > 0], 80)
        ditch_paths = flow_acc > ditch_threshold

        # Skeletonize to get centerlines
        from scipy.ndimage import binary_erosion, binary_dilation
        skeleton = ditch_paths & ~binary_erosion(ditch_paths, iterations=1)

        ditch_rows, ditch_cols = np.where(skeleton)

        step = 25
        num_ditches = 0

        for i in range(0, len(ditch_rows), step):
            if i + step >= len(ditch_rows):
                break

            seg_rows = ditch_rows[i:i + step]
            seg_cols = ditch_cols[i:i + step]

            if len(seg_rows) < 3:
                continue

            points = []
            for r, c in zip(seg_rows, seg_cols):
                x = transform[2] + c * transform[0]
                y = transform[5] + r * transform[4]
                points.append((x, y))

            if len(points) < 2:
                continue

            try:
                line = LineString(points)
                length_m = line.length
            except:
                continue

            if length_m < self.costs.drainage_ditch_min_length:
                continue

            centroid = line.centroid
            if not (fest_bounds[0] - 100 < centroid.x < fest_bounds[2] + 100 and
                    fest_bounds[1] - 100 < centroid.y < fest_bounds[3] + 100):
                continue

            mid_idx = len(seg_rows) // 2
            mid_row, mid_col = seg_rows[mid_idx], seg_cols[mid_idx]

            local_flood = self._sample_risk(flood_risk, mid_row, mid_col, 5)
            local_mud = self._sample_risk(mud_risk, mid_row, mid_col, 5)
            upstream = flow_acc[mid_row, mid_col]

            zone_name, zone_priority = self._get_zone_info(
                centroid, festival_zones, zone_priorities
            )

            cost = estimate_feature_cost(
                'ditch',
                length_m=length_m,
                costs=self.costs
            )

            benefit = self._calculate_ditch_benefit(
                length_m, upstream, local_flood, local_mud, zone_priority
            )

            candidate = CandidateFeature(
                feature_id=feature_id,
                feature_type='ditch',
                geometry=line,
                length_m=length_m,
                upstream_cells=int(upstream),
                mean_slope=float(np.mean(slope[seg_rows, seg_cols])),
                elevation=float(np.mean(elevation[seg_rows, seg_cols])),
                local_flood_risk=local_flood,
                local_mud_risk=local_mud,
                zone_name=zone_name,
                zone_priority=zone_priority,
                estimated_cost=cost,
                estimated_benefit=benefit,
                benefit_cost_ratio=benefit / cost if cost > 0 else 0
            )

            self.candidates.append(candidate)
            feature_id += 1
            num_ditches += 1

            if num_ditches >= 500:  # Limit candidates
                break

        logger.info(f"    Found {num_ditches} drainage ditch candidates")

        logger.info("  Identifying interception ditch locations...")

        num_interception = 0

        for idx, zone in festival_zones.iterrows():
            zone_name = zone.get('name', f'Zone_{idx}')
            zone_geom = zone.geometry

            if zone_geom is None or zone_geom.is_empty:
                continue

            priority = zone_priorities.get(zone_name, 0.5)

            if priority < 0.6:
                continue

            bounds = zone_geom.bounds

            # Create line along northern edge (assuming general south flow)
            # This is simplified - ideally would use flow direction
            y_top = bounds[3] + 20  # 20m upslope
            line = LineString([
                (bounds[0] - 10, y_top),
                (bounds[2] + 10, y_top)
            ])

            length_m = line.length

            if length_m < self.costs.interception_ditch_min_length:
                continue

            centroid = zone_geom.centroid
            col = int((centroid.x - transform[2]) / transform[0])
            row = int((centroid.y - transform[5]) / transform[4])

            row = max(0, min(row, flood_risk.shape[0] - 1))
            col = max(0, min(col, flood_risk.shape[1] - 1))

            local_flood = self._sample_risk(flood_risk, row, col, 20)
            local_mud = self._sample_risk(mud_risk, row, col, 20)

            cost = estimate_feature_cost(
                'interception_ditch',
                length_m=length_m,
                costs=self.costs
            )

            benefit = self._calculate_interception_benefit(
                length_m, local_flood, local_mud, priority
            )

            candidate = CandidateFeature(
                feature_id=feature_id,
                feature_type='interception_ditch',
                geometry=line,
                length_m=length_m,
                local_flood_risk=local_flood,
                local_mud_risk=local_mud,
                zone_name=zone_name,
                zone_priority=priority,
                estimated_cost=cost,
                estimated_benefit=benefit,
                benefit_cost_ratio=benefit / cost if cost > 0 else 0
            )

            self.candidates.append(candidate)
            feature_id += 1
            num_interception += 1

        logger.info(f"    Found {num_interception} interception ditch candidates")

        logger.info(f"  Total candidates: {len(self.candidates)}")

        return self.candidates

    def optimize(
            self,
            budget: float,
            candidates: Optional[List[CandidateFeature]] = None,
            method: str = 'greedy'
    ) -> BudgetOptimizationResult:
        """
        Select optimal infrastructure within budget constraint.

        Args:
            budget: Total budget in DKK
            candidates: List of candidates (uses self.candidates if None)
            method: Optimization method ('greedy' or 'dynamic')

        Returns:
            BudgetOptimizationResult with selected features
        """
        if candidates is None:
            candidates = self.candidates

        if not candidates:
            raise ValueError("No candidates to optimize. Run generate_candidates first.")

        logger.info(f"Optimizing {len(candidates)} candidates for budget {format_budget(budget)}")

        if method == 'greedy':
            result = self._greedy_optimize(budget, candidates)
        elif method == 'dynamic':
            result = self._dynamic_optimize(budget, candidates)
        else:
            raise ValueError(f"Unknown method: {method}")

        logger.info(result.summary())

        return result

    def _greedy_optimize(
            self,
            budget: float,
            candidates: List[CandidateFeature]
    ) -> BudgetOptimizationResult:
        """
        Greedy optimization: select features by best benefit/cost ratio.
        """
        sorted_candidates = sorted(
            candidates,
            key=lambda x: x.benefit_cost_ratio,
            reverse=True
        )

        result = BudgetOptimizationResult(
            budget=budget,
            total_cost=0.0,
            total_benefit=0.0
        )

        remaining = budget
        selected_geoms = []  # To check for overlaps

        for candidate in sorted_candidates:
            if candidate.estimated_cost > remaining:
                result.rejected_features.append(candidate)
                continue

            if self._check_overlap(candidate.geometry, selected_geoms):
                result.rejected_features.append(candidate)
                continue

            candidate.selected = True
            result.selected_features.append(candidate)
            selected_geoms.append(candidate.geometry)

            result.total_cost += candidate.estimated_cost
            result.total_benefit += candidate.estimated_benefit
            remaining -= candidate.estimated_cost

            if candidate.feature_type == 'retention_basin':
                result.retention_basins += 1
            elif candidate.feature_type == 'ditch':
                result.drainage_ditches += 1
            elif candidate.feature_type == 'interception_ditch':
                result.interception_ditches += 1
            elif candidate.feature_type == 'drain_point':
                result.drain_points += 1

        result.remaining_budget = remaining
        result.budget_utilization = result.total_cost / budget if budget > 0 else 0

        # Estimate risk reduction (simplified model)
        total_possible_benefit = sum(c.estimated_benefit for c in candidates)
        achieved_benefit = result.total_benefit

        if total_possible_benefit > 0:
            result.flood_risk_reduction = (achieved_benefit / total_possible_benefit) * 0.47
            result.mud_risk_reduction = (achieved_benefit / total_possible_benefit) * 0.28

        return result

    def _dynamic_optimize(
            self,
            budget: float,
            candidates: List[CandidateFeature]
    ) -> BudgetOptimizationResult:
        """
        Dynamic programming optimization (0-1 knapsack variant).
        More optimal but slower for large candidate sets.
        """
        if len(candidates) > 200:
            logger.warning("Large candidate set, using greedy optimization")
            return self._greedy_optimize(budget, candidates)

        n = len(candidates)

        # Discretize budget (resolution: 10,000 DKK)
        resolution = 10000
        W = int(budget / resolution) + 1

        costs = [int(c.estimated_cost / resolution) + 1 for c in candidates]
        benefits = [c.estimated_benefit for c in candidates]

        dp = [[0.0] * (W + 1) for _ in range(n + 1)]

        for i in range(1, n + 1):
            for w in range(W + 1):
                if costs[i - 1] <= w:
                    dp[i][w] = max(
                        dp[i - 1][w],
                        dp[i - 1][w - costs[i - 1]] + benefits[i - 1]
                    )
                else:
                    dp[i][w] = dp[i - 1][w]

        result = BudgetOptimizationResult(
            budget=budget,
            total_cost=0.0,
            total_benefit=dp[n][W]
        )

        w = W
        for i in range(n, 0, -1):
            if dp[i][w] != dp[i - 1][w]:
                candidate = candidates[i - 1]
                candidate.selected = True
                result.selected_features.append(candidate)
                result.total_cost += candidate.estimated_cost
                w -= costs[i - 1]

                if candidate.feature_type == 'retention_basin':
                    result.retention_basins += 1
                elif candidate.feature_type == 'ditch':
                    result.drainage_ditches += 1
                elif candidate.feature_type == 'interception_ditch':
                    result.interception_ditches += 1
            else:
                result.rejected_features.append(candidates[i - 1])

        result.remaining_budget = budget - result.total_cost
        result.budget_utilization = result.total_cost / budget if budget > 0 else 0

        total_possible_benefit = sum(c.estimated_benefit for c in candidates)
        if total_possible_benefit > 0:
            result.flood_risk_reduction = (result.total_benefit / total_possible_benefit) * 0.47
            result.mud_risk_reduction = (result.total_benefit / total_possible_benefit) * 0.28

        return result

    def compare_budgets(
            self,
            budgets: List[float],
            candidates: Optional[List[CandidateFeature]] = None
    ) -> Dict[float, BudgetOptimizationResult]:
        """
        Compare optimization results across different budget levels.

        Args:
            budgets: List of budget amounts to compare
            candidates: Candidate features

        Returns:
            Dict mapping budget to result
        """
        if candidates is None:
            candidates = self.candidates

        results = {}

        for budget in sorted(budgets):
            for c in candidates:
                c.selected = False

            results[budget] = self.optimize(budget, candidates)

        return results

    def _default_zone_priorities(self, zones: gpd.GeoDataFrame) -> Dict[str, float]:
        """Generate default zone priorities based on zone type."""
        priorities = {}

        for idx, row in zones.iterrows():
            name = row.get('name', f'Zone_{idx}')
            zone_type = row.get('type', '').upper()

            if 'HANDICAP' in name.upper():
                priority = 1.0
            elif 'FESTIVAL SITE' in name.upper():
                priority = 0.95
            elif 'COMMUNITY' in zone_type:
                priority = 0.8
            elif 'SPECIAL' in zone_type:
                priority = 0.75
            elif 'CAMPING' in zone_type:
                priority = 0.7
            else:
                priority = 0.5

            priorities[name] = priority

        return priorities

    def _sample_risk(
            self,
            risk_array: np.ndarray,
            row: int,
            col: int,
            radius: int
    ) -> float:
        """Sample mean risk in a neighborhood."""
        r1 = max(0, row - radius)
        r2 = min(risk_array.shape[0], row + radius)
        c1 = max(0, col - radius)
        c2 = min(risk_array.shape[1], col + radius)

        region = risk_array[r1:r2, c1:c2]
        return float(np.nanmean(region))

    def _get_zone_info(
            self,
            point: Point,
            zones: gpd.GeoDataFrame,
            priorities: Dict[str, float]
    ) -> Tuple[str, float]:
        """Get zone name and priority for a point."""
        for idx, row in zones.iterrows():
            if row.geometry and row.geometry.contains(point):
                name = row.get('name', f'Zone_{idx}')
                return name, priorities.get(name, 0.5)

        return "Outside Festival", 0.3

    def _calculate_basin_benefit(
            self,
            upstream_cells: int,
            flood_risk: float,
            mud_risk: float,
            zone_priority: float,
            area_m2: float
    ) -> float:
        """Calculate benefit score for a retention basin."""
        # Benefit factors:
        # - More upstream catchment = more water captured
        # - Higher local risk = more benefit from intervention
        # - Higher zone priority = more important
        # - Larger area = more capacity

        upstream_factor = np.log10(upstream_cells + 1) / 5  # Normalize
        risk_factor = (flood_risk * 0.7 + mud_risk * 0.3)
        size_factor = np.sqrt(area_m2) / 45  # Normalize to ~1 for typical basin

        benefit = (
                          upstream_factor * 0.3 +
                          risk_factor * 0.4 +
                          zone_priority * 0.2 +
                          size_factor * 0.1
                  ) * self.benefits.retention_basin_flood_reduction * 1000

        return max(0, benefit)

    def _calculate_ditch_benefit(
            self,
            length_m: float,
            upstream_cells: int,
            flood_risk: float,
            mud_risk: float,
            zone_priority: float
    ) -> float:
        """Calculate benefit score for a drainage ditch."""
        length_factor = min(length_m / 100, 1.0)
        upstream_factor = np.log10(upstream_cells + 1) / 4
        risk_factor = (flood_risk * 0.7 + mud_risk * 0.3)

        benefit = (
                          length_factor * 0.25 +
                          upstream_factor * 0.25 +
                          risk_factor * 0.35 +
                          zone_priority * 0.15
                  ) * self.benefits.drainage_ditch_flood_reduction * 500

        return max(0, benefit)

    def _calculate_interception_benefit(
            self,
            length_m: float,
            flood_risk: float,
            mud_risk: float,
            zone_priority: float
    ) -> float:
        """Calculate benefit score for an interception ditch."""
        length_factor = min(length_m / 150, 1.0)
        risk_factor = (flood_risk * 0.6 + mud_risk * 0.4)

        benefit = (
                          length_factor * 0.3 +
                          risk_factor * 0.4 +
                          zone_priority * 0.3
                  ) * self.benefits.interception_ditch_flood_reduction * 400

        return max(0, benefit)

    def _check_overlap(
            self,
            geometry: object,
            existing: List[object],
            buffer: float = 10.0
    ) -> bool:
        """Check if geometry overlaps with existing features."""
        if not existing:
            return False

        buffered = geometry.buffer(buffer)

        for geom in existing:
            if buffered.intersects(geom):
                return True

        return False


def run_budget_optimization(
        elevation: np.ndarray,
        slope: np.ndarray,
        flow_acc: np.ndarray,
        flood_risk: np.ndarray,
        mud_risk: np.ndarray,
        transform: object,
        festival_zones: gpd.GeoDataFrame,
        budget: float = 5_000_000,
        output_dir: Optional[Path] = None
) -> BudgetOptimizationResult:
    """
    Convenience function to run budget optimization.

    Args:
        elevation, slope, flow_acc: Terrain arrays
        flood_risk, mud_risk: Risk arrays
        transform: Rasterio transform
        festival_zones: Zone boundaries
        budget: Total budget in DKK
        output_dir: Optional output directory

    Returns:
        Optimization result
    """
    optimizer = BudgetOptimizer()

    candidates = optimizer.generate_candidates(
        elevation=elevation,
        slope=slope,
        flow_acc=flow_acc,
        flood_risk=flood_risk,
        mud_risk=mud_risk,
        transform=transform,
        festival_zones=festival_zones
    )

    result = optimizer.optimize(budget, candidates)

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        gdf = result.to_geodataframe()
        if len(gdf) > 0:
            gdf.to_file(
                output_dir / f'drainage_budget_{int(budget / 1e6)}M.geojson',
                driver='GeoJSON'
            )

        with open(output_dir / f'budget_summary_{int(budget / 1e6)}M.txt', 'w') as f:
            f.write(result.summary())

        logger.info(f"Exported results to {output_dir}")

    return result
"""
Drainage Optimization Module
Identifies optimal locations for drainage infrastructure.
"""

import logging
from typing import Tuple, List, Dict, Optional
import numpy as np
from dataclasses import dataclass, field
from scipy import ndimage
from scipy.ndimage import label
from scipy.spatial import distance
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, MultiPoint
from shapely.ops import linemerge

from config.settings import ZONE_WEIGHTS, CRS_UTM32

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DrainageFeature:
    feature_type: str
    geometry: object
    priority: float
    effectiveness: float
    cost_index: float
    protected_area_m2: float
    notes: str

    def to_dict(self) -> dict:
        return {
            "feature_type": self.feature_type,
            "priority": self.priority,
            "effectiveness": self.effectiveness,
            "cost_index": self.cost_index,
            "protected_area_m2": self.protected_area_m2,
            "notes": self.notes,
        }


@dataclass
class DrainagePlan:
    features: List[DrainageFeature]
    total_cost_index: float
    protected_area_m2: float
    overall_risk_reduction: float
    recommendations: List[str]

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        data = [f.to_dict() for f in self.features]
        geometries = [f.geometry for f in self.features]
        return gpd.GeoDataFrame(data, geometry=geometries, crs=CRS_UTM32)


class DrainageOptimizer:
    """Optimizes drainage infrastructure placement based on flood/mud risk analysis."""

    def __init__(
            self,
            elevation: np.ndarray,
            resolution: float,
            transform: object,
            flow_direction: np.ndarray,
            flow_accumulation: np.ndarray,
            slope: np.ndarray,
            flood_risk: np.ndarray,
            mud_risk: np.ndarray,
            festival_zones: Optional[gpd.GeoDataFrame] = None
    ):
        self.elevation = elevation
        self.resolution = resolution
        self.transform = transform
        self.cell_area = resolution ** 2
        self.flow_dir = flow_direction
        self.flow_acc = flow_accumulation
        self.slope = slope
        self.flood_risk = flood_risk
        self.mud_risk = mud_risk
        self.festival_zones = festival_zones

        self.shape = elevation.shape
        self.valid_mask = ~np.isnan(elevation)

        self.combined_risk = np.nanmean([flood_risk, mud_risk], axis=0)
        self.zone_priority = self._create_zone_priority_mask()

        logger.info("DrainageOptimizer initialized")

    def _create_zone_priority_mask(self) -> np.ndarray:
        priority = np.ones(self.shape) * 0.5

        if self.festival_zones is None:
            return priority

        zone_weights = ZONE_WEIGHTS

        for idx, row in self.festival_zones.iterrows():
            zone_type = row.get('zone_type', 'other')
            weight = zone_weights.get_weight(zone_type)

            geom = row.geometry
            if geom is None:
                continue

            minx, miny, maxx, maxy = geom.bounds

            col_min = int((minx - self.transform.c) / self.transform.a)
            col_max = int((maxx - self.transform.c) / self.transform.a)
            row_max = int((miny - self.transform.f) / self.transform.e)  # Note: e is negative
            row_min = int((maxy - self.transform.f) / self.transform.e)

            row_min = max(0, row_min)
            row_max = min(self.shape[0], row_max)
            col_min = max(0, col_min)
            col_max = min(self.shape[1], col_max)

            for r in range(row_min, row_max):
                for c in range(col_min, col_max):
                    x = self.transform.c + c * self.transform.a + self.transform.a / 2
                    y = self.transform.f + r * self.transform.e + self.transform.e / 2
                    pt = Point(x, y)
                    if geom.contains(pt):
                        priority[r, c] = weight

        return priority

    def _pixel_to_coord(self, row: int, col: int) -> Tuple[float, float]:
        x = self.transform.c + col * self.transform.a + self.transform.a / 2
        y = self.transform.f + row * self.transform.e + self.transform.e / 2
        return (x, y)

    def _coord_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        col = int((x - self.transform.c) / self.transform.a)
        row = int((y - self.transform.f) / self.transform.e)
        return (row, col)

    def identify_natural_drainage_paths(
            self,
            min_accumulation: int = 100,
            max_slope: float = 15.0
    ) -> List[DrainageFeature]:
        """Identify natural drainage paths that could be enhanced with ditches."""
        logger.info("Identifying natural drainage paths...")

        drainage_paths = (
                (self.flow_acc >= min_accumulation) &
                (self.slope <= max_slope) &
                self.valid_mask
        )

        high_risk_nearby = ndimage.maximum_filter(self.combined_risk, size=5)
        drainage_paths = drainage_paths & (high_risk_nearby > 0.4)

        labeled, num_features = label(drainage_paths)
        features = []

        for region_id in range(1, num_features + 1):
            region_mask = labeled == region_id
            region_size = np.sum(region_mask)

            if region_size < 10:
                continue

            rows, cols = np.where(region_mask)

            if len(rows) < 2:
                continue

            acc_values = self.flow_acc[rows, cols]
            order = np.argsort(acc_values)

            coords = [self._pixel_to_coord(rows[i], cols[i]) for i in order[::max(1, len(order) // 20)]]

            if len(coords) >= 2:
                try:
                    line = LineString(coords)

                    mean_risk = np.nanmean(self.combined_risk[region_mask])
                    mean_priority = np.nanmean(self.zone_priority[region_mask])
                    max_acc = np.max(self.flow_acc[region_mask])

                    priority = 0.4 * mean_risk + 0.3 * mean_priority + 0.3 * (np.log10(max_acc) / 4)
                    priority = np.clip(priority, 0, 1)

                    protected_area = float(max_acc * self.cell_area)

                    features.append(DrainageFeature(
                        feature_type="ditch",
                        geometry=line,
                        priority=float(priority),
                        effectiveness=0.7,
                        cost_index=line.length / 100,
                        protected_area_m2=protected_area,
                        notes=f"Natural drainage path, flow acc={max_acc:.0f}"
                    ))
                except Exception as e:
                    logger.warning(f"Error creating line for region {region_id}: {e}")

        logger.info(f"Found {len(features)} natural drainage paths")
        return features

    def identify_retention_areas(
            self,
            min_area_m2: float = 100,
            max_slope: float = 5.0,
            min_depth: float = 0.3
    ) -> List[DrainageFeature]:
        """Identify suitable locations for retention ponds/basins."""
        logger.info("Identifying retention pond locations...")

        local_min = ndimage.minimum_filter(self.elevation, size=11)
        is_depression = (
                (self.elevation <= local_min + 0.3) &
                (self.slope <= max_slope) &
                (self.flow_acc >= 50) &
                self.valid_mask
        )

        is_depression = is_depression & (self.zone_priority < 0.8)

        risk_dilated = ndimage.maximum_filter(self.combined_risk, size=15)
        is_depression = is_depression & (risk_dilated > 0.3)

        labeled, num_features = label(is_depression)
        features = []

        for region_id in range(1, num_features + 1):
            region_mask = labeled == region_id
            area = np.sum(region_mask) * self.cell_area

            if area < min_area_m2:
                continue

            rows, cols = np.where(region_mask)
            center_row = int(np.mean(rows))
            center_col = int(np.mean(cols))

            points = [self._pixel_to_coord(rows[i], cols[i])
                      for i in range(0, len(rows), max(1, len(rows) // 50))]

            if len(points) >= 3:
                try:
                    polygon = MultiPoint(points).convex_hull

                    max_acc = np.max(self.flow_acc[region_mask])
                    nearby_risk = risk_dilated[center_row, center_col]

                    priority = 0.5 * nearby_risk + 0.5 * (np.log10(max_acc + 1) / 4)
                    priority = np.clip(priority, 0, 1)

                    effectiveness = min(0.9, area / 1000 * 0.1 + max_acc / 1000 * 0.1)
                    storage_m3 = area * 0.5

                    features.append(DrainageFeature(
                        feature_type="retention_pond",
                        geometry=polygon,
                        priority=float(priority),
                        effectiveness=float(effectiveness),
                        cost_index=area / 500,
                        protected_area_m2=float(max_acc * self.cell_area),
                        notes=f"Depression, area={area:.0f}m², storage={storage_m3:.0f}m³"
                    ))
                except Exception as e:
                    logger.warning(f"Error creating polygon for region {region_id}: {e}")

        logger.info(f"Found {len(features)} retention pond locations")
        return features

    def identify_interception_ditches(
            self,
            risk_threshold: float = 0.5
    ) -> List[DrainageFeature]:
        """Identify locations for interception ditches to protect high-priority areas."""
        logger.info("Identifying interception ditch locations...")

        critical_areas = (
                (self.zone_priority >= 0.7) &
                (self.combined_risk >= risk_threshold) &
                self.valid_mask
        )

        critical_dilated = ndimage.binary_dilation(critical_areas, iterations=10)
        interception_zone = critical_dilated & ~critical_areas

        interception_zone = (
                interception_zone &
                (self.slope >= 1) &
                (self.slope <= 10) &
                (self.flow_acc >= 20)
        )

        edge_x = ndimage.sobel(self.elevation, axis=1)
        edge_y = ndimage.sobel(self.elevation, axis=0)
        edges = np.sqrt(edge_x ** 2 + edge_y ** 2) > 0.5

        interception_zone = interception_zone & edges

        labeled, num_features = label(interception_zone)
        features = []

        for region_id in range(1, num_features + 1):
            region_mask = labeled == region_id
            region_size = np.sum(region_mask)

            if region_size < 5:
                continue

            rows, cols = np.where(region_mask)
            elevs = self.elevation[rows, cols]
            order = np.argsort(elevs)

            coords = [self._pixel_to_coord(rows[i], cols[i]) for i in order[::max(1, len(order) // 15)]]

            if len(coords) >= 2:
                try:
                    line = LineString(coords)

                    mean_downstream_priority = np.nanmean(self.zone_priority[critical_areas])
                    mean_downstream_risk = np.nanmean(self.combined_risk[critical_areas])

                    priority = 0.5 * mean_downstream_priority + 0.5 * mean_downstream_risk

                    features.append(DrainageFeature(
                        feature_type="interception_ditch",
                        geometry=line,
                        priority=float(priority),
                        effectiveness=0.8,
                        cost_index=line.length / 80,
                        protected_area_m2=float(np.sum(critical_areas) * self.cell_area),
                        notes="Upslope interception to protect high-priority area"
                    ))
                except Exception as e:
                    logger.warning(f"Error creating interception ditch {region_id}: {e}")

        logger.info(f"Found {len(features)} interception ditch locations")
        return features

    def identify_drain_points(
            self,
            min_accumulation: int = 500
    ) -> List[DrainageFeature]:
        """Identify point locations for drain inlets or culverts."""
        logger.info("Identifying drain point locations...")

        high_acc = self.flow_acc >= min_accumulation
        local_max = ndimage.maximum_filter(self.flow_acc, size=5)
        is_local_max = (self.flow_acc == local_max) & high_acc & self.valid_mask

        near_festival = self.zone_priority > 0.3
        is_local_max = is_local_max & near_festival

        rows, cols = np.where(is_local_max)
        features = []

        for i in range(len(rows)):
            r, c = rows[i], cols[i]
            coord = self._pixel_to_coord(r, c)

            acc = self.flow_acc[r, c]
            risk = self.combined_risk[r, c]
            zone_p = self.zone_priority[r, c]

            priority = 0.3 * risk + 0.3 * zone_p + 0.4 * (np.log10(acc) / 4)
            priority = np.clip(priority, 0, 1)

            features.append(DrainageFeature(
                feature_type="drain_point",
                geometry=Point(coord),
                priority=float(priority),
                effectiveness=0.6,
                cost_index=1.0,
                protected_area_m2=float(acc * self.cell_area),
                notes=f"Flow concentration point, catchment={acc:.0f} cells"
            ))

        features.sort(key=lambda f: f.priority, reverse=True)
        features = features[:50]

        logger.info(f"Found {len(features)} drain point locations")
        return features

    def optimize_drainage_plan(
            self,
            max_cost_index: float = 100,
            min_priority: float = 0.3
    ) -> DrainagePlan:
        """Generate optimized drainage plan within cost constraints."""
        logger.info("Generating optimized drainage plan...")

        all_features = []
        all_features.extend(self.identify_natural_drainage_paths())
        all_features.extend(self.identify_retention_areas())
        all_features.extend(self.identify_interception_ditches())
        all_features.extend(self.identify_drain_points())

        candidates = [f for f in all_features if f.priority >= min_priority]
        candidates.sort(key=lambda f: f.priority * f.effectiveness / (f.cost_index + 0.1), reverse=True)

        selected = []
        total_cost = 0

        for feature in candidates:
            if total_cost + feature.cost_index <= max_cost_index:
                selected.append(feature)
                total_cost += feature.cost_index

        total_protected = sum(f.protected_area_m2 for f in selected)

        if len(selected) > 0:
            avg_effectiveness = np.mean([f.effectiveness for f in selected])
            risk_reduction = avg_effectiveness * len(selected) / (len(selected) + 5)
        else:
            risk_reduction = 0

        recommendations = self._generate_recommendations(selected)

        plan = DrainagePlan(
            features=selected,
            total_cost_index=total_cost,
            protected_area_m2=total_protected,
            overall_risk_reduction=risk_reduction,
            recommendations=recommendations
        )

        logger.info(f"Generated plan with {len(selected)} features, cost={total_cost:.1f}")
        return plan

    def _generate_recommendations(self, features: List[DrainageFeature]) -> List[str]:
        recommendations = []

        type_counts = {}
        for f in features:
            type_counts[f.feature_type] = type_counts.get(f.feature_type, 0) + 1

        if "retention_pond" in type_counts:
            recommendations.append(
                f"Install {type_counts['retention_pond']} retention basin(s) to capture "
                f"and slowly release stormwater. Prioritize locations with highest flow accumulation."
            )

        if "ditch" in type_counts:
            recommendations.append(
                f"Construct {type_counts['ditch']} drainage ditch(es) along natural flow paths. "
                f"Ensure proper grading and outlet connections."
            )

        if "interception_ditch" in type_counts:
            recommendations.append(
                f"Install {type_counts['interception_ditch']} interception ditch(es) upslope "
                f"of critical festival areas to redirect runoff before it reaches high-priority zones."
            )

        if "drain_point" in type_counts:
            recommendations.append(
                f"Place {type_counts['drain_point']} drain inlet(s) at flow concentration points. "
                f"Connect to underground drainage or swales."
            )

        recommendations.extend([
            "Consider temporary solutions (e.g., straw bales, sandbags) for high-risk areas "
            "that cannot receive permanent infrastructure.",
            "Maintain vegetation cover on slopes to reduce erosion and increase infiltration.",
            "Pre-position pumping equipment near retention basins for extreme events.",
            "Mark high-risk pathways on operational maps for monitoring during rain events."
        ])

        return recommendations

    def export_plan(self, plan: DrainagePlan, output_path: str):
        gdf = plan.to_geodataframe()
        gdf.to_file(output_path, driver='GeoJSON')
        logger.info(f"Exported drainage plan to {output_path}")


class DrainageEvaluator:
    """Evaluates the effectiveness of a drainage plan."""

    def __init__(
            self,
            plan: DrainagePlan,
            original_flood_risk: np.ndarray,
            original_mud_risk: np.ndarray
    ):
        self.plan = plan
        self.original_flood_risk = original_flood_risk
        self.original_mud_risk = original_mud_risk

    def estimate_risk_reduction(self) -> Dict[str, float]:
        total_original_risk = np.nanmean(self.original_flood_risk)
        feature_reduction = sum(f.effectiveness * f.priority * 0.1 for f in self.plan.features)
        estimated_new_risk = max(0.1, total_original_risk - feature_reduction)

        return {
            "original_mean_flood_risk": float(total_original_risk),
            "estimated_new_flood_risk": float(estimated_new_risk),
            "estimated_reduction_pct": float(100 * (1 - estimated_new_risk / total_original_risk)),
            "num_features": len(self.plan.features),
            "total_protected_area_ha": float(self.plan.protected_area_m2 / 10000),
        }
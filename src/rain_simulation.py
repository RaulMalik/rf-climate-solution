"""
Rain Simulation Module
Simulates surface water flow during rain events to identify flood and mud risk areas.
"""

import logging
from typing import Tuple, Optional, Dict, List
import numpy as np
from dataclasses import dataclass
from scipy import ndimage

from config.settings import SIM_PARAMS, SOIL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    water_depth: np.ndarray
    max_water_depth: np.ndarray
    flood_duration: np.ndarray
    runoff_volume: np.ndarray
    mud_risk: np.ndarray
    flood_risk: np.ndarray
    flow_velocity: np.ndarray
    infiltrated: np.ndarray
    metadata: dict


class RainSimulator:
    """Simulates surface water flow using simplified Saint-Venant and infiltration models."""

    def __init__(
            self,
            elevation: np.ndarray,
            resolution: float,
            flow_direction: np.ndarray,
            flow_accumulation: np.ndarray,
            slope: np.ndarray,
            soil_infiltration: np.ndarray,
            soil_mud_susceptibility: np.ndarray,
            params: Optional[object] = None
    ):
        self.elevation = elevation.astype(np.float64)
        self.resolution = resolution
        self.cell_area = resolution ** 2
        self.flow_dir = flow_direction
        self.flow_acc = flow_accumulation
        self.slope = slope
        self.infiltration_rate = soil_infiltration
        self.mud_susceptibility = soil_mud_susceptibility

        self.params = params or SIM_PARAMS
        self.shape = elevation.shape

        self.valid_mask = ~np.isnan(elevation) & (elevation > -9000)

        self._setup_flow_routing()

        logger.info(f"RainSimulator initialized: {self.shape[0]}x{self.shape[1]} cells")

    def _setup_flow_routing(self):
        self.dir_offsets = {
            1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
            16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1),
        }

        self.dir_distances = {
            1: 1.0, 2: 1.414, 4: 1.0, 8: 1.414,
            16: 1.0, 32: 1.414, 64: 1.0, 128: 1.414,
        }

        rows, cols = self.shape
        self.downstream_idx = np.full(self.shape, -1, dtype=int)

        for i in range(rows):
            for j in range(cols):
                dir_code = self.flow_dir[i, j]
                if dir_code in self.dir_offsets:
                    di, dj = self.dir_offsets[dir_code]
                    ni, nj = i + di, j + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        self.downstream_idx[i, j] = ni * cols + nj

    def run_simulation(
            self,
            rain_intensity_mm_hr: float,
            duration_hours: float = None,
            time_step_minutes: float = None,
            scenario_name: str = "custom"
    ) -> SimulationResult:
        duration = duration_hours or self.params.simulation_duration_hours
        dt_minutes = time_step_minutes or self.params.time_step_minutes
        dt_hours = dt_minutes / 60.0

        num_steps = int(duration * 60 / dt_minutes)

        logger.info(f"Running simulation: {scenario_name}")
        logger.info(f"  Rain intensity: {rain_intensity_mm_hr} mm/hr")
        logger.info(f"  Duration: {duration} hours ({num_steps} steps)")

        water_depth = np.zeros(self.shape, dtype=np.float64)
        max_water_depth = np.zeros(self.shape, dtype=np.float64)
        flood_duration = np.zeros(self.shape, dtype=np.float64)
        total_runoff = np.zeros(self.shape, dtype=np.float64)
        total_infiltrated = np.zeros(self.shape, dtype=np.float64)
        max_velocity = np.zeros(self.shape, dtype=np.float64)

        rain_per_step_mm = rain_intensity_mm_hr * dt_hours
        rain_per_step_m = rain_per_step_mm / 1000.0

        # Base infiltration scaled by soil property (e.g. sand ~25-50 mm/hr, clay ~1-5 mm/hr)
        base_infiltration_mm_hr = 5 + 45 * self.infiltration_rate
        max_infiltration_per_step_m = (base_infiltration_mm_hr * dt_hours) / 1000.0

        for step in range(num_steps):
            water_depth += rain_per_step_m

            # Infiltration decreases as soil becomes saturated (decay with cumulative infiltration)
            saturation_factor = np.exp(-total_infiltrated / 50)
            actual_infiltration = np.minimum(
                water_depth,
                max_infiltration_per_step_m * saturation_factor
            )
            actual_infiltration = np.where(self.valid_mask, actual_infiltration, 0)

            water_depth -= actual_infiltration
            total_infiltrated += actual_infiltration * 1000

            # Simplified kinematic wave routing
            water_depth = self._route_flow(water_depth, dt_hours)

            max_water_depth = np.maximum(max_water_depth, water_depth)

            flood_mask = water_depth > self.params.flood_threshold_m
            flood_duration = np.where(flood_mask, flood_duration + dt_hours, flood_duration)

            velocity = self._compute_velocity(water_depth)
            max_velocity = np.maximum(max_velocity, velocity)

            outflow = self._compute_outflow(water_depth, velocity, dt_hours)
            total_runoff += outflow * self.cell_area

            if (step + 1) % (num_steps // 5) == 0:
                logger.debug(f"  Step {step + 1}/{num_steps}, max depth: {np.nanmax(water_depth):.3f}m")

        flood_risk = self._compute_flood_risk(max_water_depth, flood_duration)
        mud_risk = self._compute_mud_risk(total_infiltrated, rain_intensity_mm_hr * duration)

        result = SimulationResult(
            water_depth=water_depth,
            max_water_depth=max_water_depth,
            flood_duration=flood_duration,
            runoff_volume=total_runoff,
            mud_risk=mud_risk,
            flood_risk=flood_risk,
            flow_velocity=max_velocity,
            infiltrated=total_infiltrated,
            metadata={
                "scenario": scenario_name,
                "rain_intensity_mm_hr": rain_intensity_mm_hr,
                "duration_hours": duration,
                "total_rain_mm": rain_intensity_mm_hr * duration,
                "time_step_minutes": dt_minutes,
                "num_steps": num_steps,
            }
        )

        logger.info(f"Simulation complete: max depth={np.nanmax(max_water_depth):.3f}m")

        return result

    def _route_flow(self, water_depth: np.ndarray, dt_hours: float) -> np.ndarray:
        dt_sec = dt_hours * 3600

        velocity = self._compute_velocity(water_depth)

        max_velocity = np.nanmax(velocity)
        if max_velocity > 0:
            max_flow_dist = max_velocity * dt_sec
            flow_fraction = np.minimum(1.0, max_flow_dist / self.resolution)
        else:
            flow_fraction = 0.0

        outflow_depth = water_depth * flow_fraction * 0.5

        new_depth = water_depth - outflow_depth

        rows, cols = self.shape
        inflow = np.zeros_like(new_depth)

        for i in range(rows):
            for j in range(cols):
                if outflow_depth[i, j] > 0 and self.downstream_idx[i, j] >= 0:
                    ni = self.downstream_idx[i, j] // cols
                    nj = self.downstream_idx[i, j] % cols
                    inflow[ni, nj] += outflow_depth[i, j]

        new_depth += inflow

        # Apply small diffusion for stability
        kernel = np.array([[0.05, 0.1, 0.05],
                           [0.1, 0.4, 0.1],
                           [0.05, 0.1, 0.05]])
        new_depth = ndimage.convolve(new_depth, kernel, mode='constant', cval=0)
        new_depth = np.where(self.valid_mask, new_depth, 0)

        return np.maximum(new_depth, 0)

    def _compute_velocity(self, water_depth: np.ndarray) -> np.ndarray:
        """
        Compute flow velocity using Manning's equation (V = (1/n) * R^(2/3) * S^(1/2)).
        Assumes sheet flow where R ≈ depth.
        """
        n = self.params.manning_coefficient

        slope_fraction = np.tan(np.radians(self.slope))
        slope_fraction = np.maximum(slope_fraction, 0.001)

        R = np.maximum(water_depth, 0)

        with np.errstate(invalid='ignore'):
            velocity = (1 / n) * (R ** 0.667) * (slope_fraction ** 0.5)

        velocity = np.where(water_depth > 0.001, velocity, 0)
        velocity = np.minimum(velocity, 5.0)

        return velocity

    def _compute_outflow(self, water_depth: np.ndarray, velocity: np.ndarray, dt_hours: float) -> np.ndarray:
        dt_sec = dt_hours * 3600
        outflow_rate = velocity * water_depth
        outflow_depth = outflow_rate * dt_sec / self.resolution
        return np.minimum(outflow_depth, water_depth)

    def _compute_flood_risk(self, max_depth: np.ndarray, flood_duration: np.ndarray) -> np.ndarray:
        """
        Compute combined flood risk index (0-1) based on depth, duration, and accumulation.
        """
        critical_depth = self.params.critical_flood_depth_m
        depth_risk = np.clip(max_depth / critical_depth, 0, 1)

        # 1 hour of flooding = 0.5 risk, 2+ hours = 1.0
        duration_risk = np.clip(flood_duration / 2.0, 0, 1)

        log_acc = np.log10(self.flow_acc + 1)
        max_log_acc = np.nanmax(log_acc)
        if max_log_acc > 0:
            acc_risk = log_acc / max_log_acc
        else:
            acc_risk = np.zeros_like(log_acc)

        flood_risk = (
                0.5 * depth_risk +
                0.3 * duration_risk +
                0.2 * acc_risk
        )

        flood_risk = np.where(self.valid_mask, flood_risk, np.nan)

        return flood_risk

    def _compute_mud_risk(self, infiltrated: np.ndarray, total_rain_mm: float) -> np.ndarray:
        """
        Compute mud risk index (0-1) based on soil susceptibility, saturation, and slope.
        """
        saturation = np.clip(infiltrated / 30, 0, 1)

        mud_risk = (
                0.6 * self.mud_susceptibility +
                0.4 * saturation * self.mud_susceptibility
        )

        slope_factor = 1 - np.clip(self.slope / 15, 0, 0.5)
        mud_risk *= slope_factor

        mud_risk = np.clip(mud_risk, 0, 1)
        mud_risk = np.where(self.valid_mask, mud_risk, np.nan)

        return mud_risk

    def run_scenario_suite(self) -> Dict[str, SimulationResult]:
        results = {}

        for scenario_name, intensity in self.params.rain_scenarios.items():
            result = self.run_simulation(
                rain_intensity_mm_hr=intensity,
                scenario_name=scenario_name
            )
            results[scenario_name] = result

        return results

    def get_critical_areas(
            self,
            result: SimulationResult,
            flood_threshold: float = 0.6,
            mud_threshold: float = 0.6
    ) -> Tuple[np.ndarray, np.ndarray]:
        flood_critical = result.flood_risk >= flood_threshold
        mud_critical = result.mud_risk >= mud_threshold
        return flood_critical, mud_critical


class MultiScenarioAnalyzer:
    """Analyzes results across multiple rain scenarios."""

    def __init__(self, results: Dict[str, SimulationResult]):
        self.results = results
        self.scenarios = list(results.keys())

    def compute_probability_weighted_risk(
            self,
            return_periods: Optional[Dict[str, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:

        default_periods = {
            "light": 0.5,
            "moderate": 1.0,
            "heavy": 5.0,
            "extreme": 10.0,
            "catastrophic": 50.0
        }

        periods = return_periods or default_periods

        probs = {k: 1.0 / v for k, v in periods.items()}
        total_prob = sum(probs.values())
        weights = {k: v / total_prob for k, v in probs.items()}

        shape = list(self.results.values())[0].flood_risk.shape
        weighted_flood = np.zeros(shape)
        weighted_mud = np.zeros(shape)

        for scenario, result in self.results.items():
            w = weights.get(scenario, 1.0 / len(self.results))
            weighted_flood += result.flood_risk * w
            weighted_mud += result.mud_risk * w

        return weighted_flood, weighted_mud

    def get_worst_case_risk(self) -> Tuple[np.ndarray, np.ndarray]:
        shape = list(self.results.values())[0].flood_risk.shape
        max_flood = np.zeros(shape)
        max_mud = np.zeros(shape)

        for result in self.results.values():
            max_flood = np.maximum(max_flood, np.nan_to_num(result.flood_risk))
            max_mud = np.maximum(max_mud, np.nan_to_num(result.mud_risk))

        return max_flood, max_mud

    def generate_summary_report(self) -> Dict:
        summary = {"scenarios": {}}

        for name, result in self.results.items():
            summary["scenarios"][name] = {
                "rain_intensity_mm_hr": result.metadata["rain_intensity_mm_hr"],
                "total_rain_mm": result.metadata["total_rain_mm"],
                "max_water_depth_m": float(np.nanmax(result.max_water_depth)),
                "mean_water_depth_m": float(np.nanmean(result.max_water_depth)),
                "max_flood_duration_hr": float(np.nanmax(result.flood_duration)),
                "mean_flood_risk": float(np.nanmean(result.flood_risk)),
                "mean_mud_risk": float(np.nanmean(result.mud_risk)),
                "area_flooded_pct": float(100 * np.nanmean(
                    result.max_water_depth > 0.05
                )),
                "critical_flood_pct": float(100 * np.nanmean(
                    result.flood_risk > 0.6
                )),
                "critical_mud_pct": float(100 * np.nanmean(
                    result.mud_risk > 0.6
                )),
            }

        weighted_flood, weighted_mud = self.compute_probability_weighted_risk()
        max_flood, max_mud = self.get_worst_case_risk()

        summary["combined"] = {
            "probability_weighted_flood_risk_mean": float(np.nanmean(weighted_flood)),
            "probability_weighted_mud_risk_mean": float(np.nanmean(weighted_mud)),
            "worst_case_flood_risk_mean": float(np.nanmean(max_flood)),
            "worst_case_mud_risk_mean": float(np.nanmean(max_mud)),
        }

        return summary
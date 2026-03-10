"""
[TEMPLATE] Cost Configuration for Climate Infrastructure
INSTRUCTIONS FOR USE:
This file serves as your baseline cost and benefit configuration.
Review and adjust the default values below to match your project's
local contractor quotes, material costs, and specific risk targets.

Current defaults are placeholders based on 2026 Danish construction estimates.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass
class InfrastructureCosts:
    """
    [USER CONFIGURATION REQUIRED]
    Cost parameters for drainage infrastructure.
    Update these base rates according to your local currency and market prices.
    """

    # --------------------------------------------------------------------------
    # 1. RETENTION BASINS
    # --------------------------------------------------------------------------
    # Costs associated with excavation, shaping, and spillways.
    # Base calculation: fixed cost + (area * per_m2 cost)

    retention_basin_per_m2: float = 800.0  # [EDIT] Unit cost per m2 footprint. Source from excavation contractor.
    retention_basin_fixed: float = 50000.0  # [EDIT] Base fixed cost (design, permits, outlet structures).
    retention_basin_min_area: float = 100.0  # [EDIT] Minimum feasible basin area (m2) for your site.
    retention_basin_max_area: float = 2000.0  # [EDIT] Maximum allowable basin area (m2) for your site.

    # --------------------------------------------------------------------------
    # 2. DRAINAGE DITCHES
    # --------------------------------------------------------------------------
    # Costs for standard profile (e.g., 0.5m depth, 1:2 side slopes).

    drainage_ditch_per_m: float = 350.0  # [EDIT] Cost per linear meter.
    drainage_ditch_min_length: float = 10.0  # [EDIT] Minimum practical segment length to construct (m).

    # --------------------------------------------------------------------------
    # 3. INTERCEPTION DITCHES
    # --------------------------------------------------------------------------
    # Costs for shallower profiles positioned perpendicular to flow.

    interception_ditch_per_m: float = 250.0  # [EDIT] Cost per linear meter.
    interception_ditch_min_length: float = 5.0  # [EDIT] Minimum practical segment length to construct (m).

    # --------------------------------------------------------------------------
    # 4. DRAIN POINTS / INLETS
    # --------------------------------------------------------------------------
    # Costs for inlet structures, grates, and connection pipes.

    drain_point_fixed: float = 15000.0  # [EDIT] Total installed cost per drain point.

    # --------------------------------------------------------------------------
    # 5. LABOR RATES
    # --------------------------------------------------------------------------
    # Reference rates for detailed/custom costing calculations.

    excavator_per_hour: float = 1200.0  # [EDIT] Hourly rate for mini excavator + operator.
    laborer_per_hour: float = 450.0  # [EDIT] Hourly rate for general laborer.
    surveyor_per_hour: float = 800.0  # [EDIT] Hourly rate for surveying/stakeout.

    # --------------------------------------------------------------------------
    # 6. OVERHEAD & CONTINGENCY
    # --------------------------------------------------------------------------
    # Multipliers applied to the base construction costs.

    mobilization_percent: float = 0.05  # [EDIT] Percentage added for equipment mobilization (e.g., 0.05 = 5%).
    contingency_percent: float = 0.15  # [EDIT] Percentage added for project contingency/buffer.
    design_engineering_percent: float = 0.10  # [EDIT] Percentage added for engineering and design fees.

    def total_multiplier(self) -> float:
        """Calculates the final markup multiplier. Do not modify the logic."""
        return 1.0 + self.mobilization_percent + self.contingency_percent + self.design_engineering_percent


@dataclass
class FeatureBenefit:
    """
    [USER CONFIGURATION REQUIRED]
    Parameters defining the assumed effectiveness of each infrastructure type.
    Update these values based on hydrological models or local climate targets.
    Scale: 0.0 (no reduction) to 1.0 (100% reduction).
    """

    # --- Retention Basin Assumptions ---
    retention_basin_flood_reduction: float = 0.60  # [EDIT] Expected flood reduction in immediate catchment.
    retention_basin_mud_reduction: float = 0.25  # [EDIT] Expected mud reduction.
    retention_basin_influence_radius: float = 150.0  # [EDIT] Downstream radius of effect (meters).

    # --- Drainage Ditch Assumptions ---
    drainage_ditch_flood_reduction: float = 0.40  # [EDIT] Expected flood reduction along the path.
    drainage_ditch_mud_reduction: float = 0.20  # [EDIT] Expected mud reduction.
    drainage_ditch_influence_width: float = 30.0  # [EDIT] Lateral distance of effect from ditch centerline (meters).

    # --- Interception Ditch Assumptions ---
    interception_ditch_flood_reduction: float = 0.35  # [EDIT] Expected flood reduction downstream.
    interception_ditch_mud_reduction: float = 0.15  # [EDIT] Expected mud reduction.
    interception_ditch_influence_depth: float = 100.0  # [EDIT] Downstream distance of protection (meters).

    # --- Drain Point Assumptions ---
    drain_point_flood_reduction: float = 0.50  # [EDIT] Expected local flood reduction.
    drain_point_mud_reduction: float = 0.10  # [EDIT] Expected mud reduction.
    drain_point_influence_radius: float = 25.0  # [EDIT] Local radius of effect (meters).


# Initialize defaults based on the templates above
DEFAULT_COSTS = InfrastructureCosts()
DEFAULT_BENEFITS = FeatureBenefit()


def estimate_feature_cost(
        feature_type: str,
        length_m: float = 0,
        area_m2: float = 0,
        costs: InfrastructureCosts = DEFAULT_COSTS,
        include_overhead: bool = True
) -> float:
    """
    Estimates the total cost for a given infrastructure feature based on the template values.
    """
    base_cost = 0.0

    if feature_type == 'retention_pond' or feature_type == 'retention_basin':
        area = max(costs.retention_basin_min_area,
                   min(area_m2, costs.retention_basin_max_area))
        base_cost = costs.retention_basin_fixed + (area * costs.retention_basin_per_m2)

    elif feature_type == 'ditch' or feature_type == 'drainage_ditch':
        length = max(costs.drainage_ditch_min_length, length_m)
        base_cost = length * costs.drainage_ditch_per_m

    elif feature_type == 'interception_ditch':
        length = max(costs.interception_ditch_min_length, length_m)
        base_cost = length * costs.interception_ditch_per_m

    elif feature_type == 'drain_point':
        base_cost = costs.drain_point_fixed

    else:
        raise ValueError(f"Unknown feature type: {feature_type}")

    if include_overhead:
        base_cost *= costs.total_multiplier()

    return base_cost


def format_budget(amount_dkk: float) -> str:
    """Formats the currency output. Adjust suffixes if switching away from DKK."""
    if amount_dkk >= 1_000_000:
        return f"{amount_dkk / 1_000_000:.2f}M DKK"
    elif amount_dkk >= 1_000:
        return f"{amount_dkk / 1_000:.1f}K DKK"
    else:
        return f"{amount_dkk:.0f} DKK"
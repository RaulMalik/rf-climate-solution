"""
Roskilde Festival Climate-Robust Infrastructure Solution
Configuration Settings

All paths and parameters for the analysis pipeline.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List


PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT = Path(r"/Users/doflame--/Desktop/roskilde_climate_solution_pitch/RoskildeData")  # create a folder with all the nessecary data here.


@dataclass
class DataPaths:
    """All data input paths"""
    # Digital Terrain Model (DTM) - 0.4m resolution GeoTIFF tiles
    dtm_folder: Path = DATA_ROOT / "DTM_616_69_TIF_UTM32-ETRS89"

    # Point Cloud data (LiDAR) - .laz files
    pointcloud_folder: Path = DATA_ROOT / "PUNKTSKY_616_69_TIF_UTM32-ETRS89"

    # GeoDanmark infrastructure data
    geodanmark_gpkg: Path = DATA_ROOT / "geodanmark_263528.gpkg"

    # GEUS Soil Map (Jordartskort 1:25.000)
    soil_shapefile_folder: Path = DATA_ROOT / "QGIS_Jord"

    # Festival Layout 2026
    festival_layout: Path = DATA_ROOT / "roskilde_layout_2026.geojson"

    # Output folder
    output_folder: Path = PROJECT_ROOT / "output"


@dataclass
class SoilProperties:
    """
    Soil drainage and infiltration properties based on GEUS legend.
    Higher infiltration_rate = better drainage = lower flood risk
    Higher mud_susceptibility = more likely to become muddy

    Values are relative indices (0-1 scale)
    """
    properties: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        # Postglacial Freshwater Layers
        "FG": {"infiltration_rate": 0.85, "mud_susceptibility": 0.15, "name": "Freshwater gravel"},
        "FS": {"infiltration_rate": 0.75, "mud_susceptibility": 0.25, "name": "Freshwater sand"},
        "FI": {"infiltration_rate": 0.25, "mud_susceptibility": 0.70, "name": "Freshwater silt"},
        "FL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Freshwater clay"},
        "FP": {"infiltration_rate": 0.20, "mud_susceptibility": 0.75, "name": "Freshwater gyttja"},
        "FT": {"infiltration_rate": 0.30, "mud_susceptibility": 0.65, "name": "Freshwater peat"},
        "FV": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Alternating freshwater beds"},
        "FK": {"infiltration_rate": 0.35, "mud_susceptibility": 0.60, "name": "Tufa, bog- and lake marl"},
        "FJ": {"infiltration_rate": 0.20, "mud_susceptibility": 0.70, "name": "Ocher and bog iron"},
        "FHG": {"infiltration_rate": 0.80, "mud_susceptibility": 0.20, "name": "Delta gravel"},
        "FHS": {"infiltration_rate": 0.70, "mud_susceptibility": 0.30, "name": "Delta sand"},
        "FHL": {"infiltration_rate": 0.15, "mud_susceptibility": 0.85, "name": "Delta clay"},

        # Postglacial Saltwater Layers
        "HG": {"infiltration_rate": 0.85, "mud_susceptibility": 0.15, "name": "Saltwater gravel"},
        "HS": {"infiltration_rate": 0.75, "mud_susceptibility": 0.25, "name": "Saltwater sand"},
        "HI": {"infiltration_rate": 0.25, "mud_susceptibility": 0.70, "name": "Saltwater silt"},
        "HL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Saltwater clay"},
        "HP": {"infiltration_rate": 0.20, "mud_susceptibility": 0.75, "name": "Saltwater gyttja"},
        "HT": {"infiltration_rate": 0.30, "mud_susceptibility": 0.65, "name": "Saltwater peat"},
        "HV": {"infiltration_rate": 0.35, "mud_susceptibility": 0.60, "name": "Alternating saltwater beds, marsh"},
        "HSG": {"infiltration_rate": 0.80, "mud_susceptibility": 0.20, "name": "Saltwater shell gravel"},

        # Aeolian Layers
        "EK": {"infiltration_rate": 0.90, "mud_susceptibility": 0.10, "name": "Aeolian dune sand"},
        "ES": {"infiltration_rate": 0.85, "mud_susceptibility": 0.15, "name": "Aeolian sand"},

        # Lateglacial Layers
        "YG": {"infiltration_rate": 0.80, "mud_susceptibility": 0.20, "name": "Saltwater gravel (lateglacial)"},
        "YS": {"infiltration_rate": 0.70, "mud_susceptibility": 0.30, "name": "Saltwater sand (lateglacial)"},
        "YL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Saltwater clay (lateglacial)"},
        "YP": {"infiltration_rate": 0.20, "mud_susceptibility": 0.75, "name": "Saltwater gyttja (lateglacial)"},

        # Proglacial Meltwater Layers
        "TG": {"infiltration_rate": 0.85, "mud_susceptibility": 0.15, "name": "Meltwater gravel"},
        "TS": {"infiltration_rate": 0.75, "mud_susceptibility": 0.25, "name": "Meltwater sand"},
        "TI": {"infiltration_rate": 0.25, "mud_susceptibility": 0.70, "name": "Meltwater silt"},
        "TL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Meltwater clay"},
        "TV": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Alternating meltwater beds"},

        # Marginal Glaciolacustrine Layers
        "ZG": {"infiltration_rate": 0.80, "mud_susceptibility": 0.20, "name": "Glaciolacustrine gravel"},
        "ZS": {"infiltration_rate": 0.70, "mud_susceptibility": 0.30, "name": "Glaciolacustrine sand"},
        "ZI": {"infiltration_rate": 0.25, "mud_susceptibility": 0.70, "name": "Glaciolacustrine silt"},
        "ZL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Glaciolacustrine clay"},
        "ZV": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Alternating glaciolacustrine beds"},

        # Glacial Meltwater Layers (D-series)
        "DG": {"infiltration_rate": 0.85, "mud_susceptibility": 0.15, "name": "Meltwater gravel"},
        "DS": {"infiltration_rate": 0.75, "mud_susceptibility": 0.25, "name": "Meltwater sand"},
        "DI": {"infiltration_rate": 0.25, "mud_susceptibility": 0.70, "name": "Meltwater silt"},
        "DL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Meltwater clay"},
        "DV": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Alternating meltwater beds"},

        # Glacial Till Layers (Moræne)
        "MG": {"infiltration_rate": 0.50, "mud_susceptibility": 0.45, "name": "Gravelly till"},
        "MS": {"infiltration_rate": 0.45, "mud_susceptibility": 0.50, "name": "Sandy till"},
        "MI": {"infiltration_rate": 0.20, "mud_susceptibility": 0.75, "name": "Silty till"},
        "ML": {"infiltration_rate": 0.08, "mud_susceptibility": 0.95, "name": "Clayey till"},
        "MV": {"infiltration_rate": 0.30, "mud_susceptibility": 0.65, "name": "Alternating till beds"},

        # Limey Till (Kalkmoræne)
        "KMG": {"infiltration_rate": 0.45, "mud_susceptibility": 0.50, "name": "Limey till, gravelly"},
        "KMS": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Limey till, sandy"},
        "KML": {"infiltration_rate": 0.08, "mud_susceptibility": 0.95, "name": "Limey till, clayey"},

        # Interglacial Layers
        "IT": {"infiltration_rate": 0.30, "mud_susceptibility": 0.65, "name": "Freshwater peat (interglacial)"},
        "QG": {"infiltration_rate": 0.80, "mud_susceptibility": 0.20, "name": "Saltwater gravel (interglacial)"},
        "QS": {"infiltration_rate": 0.70, "mud_susceptibility": 0.30, "name": "Saltwater sand (interglacial)"},
        "QL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Saltwater clay (interglacial)"},

        # Pre-Quaternary and Other Geological Layers
        "BK": {"infiltration_rate": 0.60, "mud_susceptibility": 0.35, "name": "Danian bryozoan limestone"},
        "K": {"infiltration_rate": 0.55, "mud_susceptibility": 0.40, "name": "Chalk and limestone"},
        "ZK": {"infiltration_rate": 0.55, "mud_susceptibility": 0.40, "name": "Danian chalk/flint"},
        "SK": {"infiltration_rate": 0.50, "mud_susceptibility": 0.45, "name": "Campanian-Maastrichtian chalk"},
        "G": {"infiltration_rate": 0.80, "mud_susceptibility": 0.20, "name": "Gravel/sand and gravel"},
        "S": {"infiltration_rate": 0.75, "mud_susceptibility": 0.25, "name": "Sand"},
        "GS": {"infiltration_rate": 0.65, "mud_susceptibility": 0.35, "name": "Miocene mica sand"},
        "GL": {"infiltration_rate": 0.15, "mud_susceptibility": 0.85, "name": "Miocene mica clay"},
        "KS": {"infiltration_rate": 0.70, "mud_susceptibility": 0.30, "name": "Miocene quartz sand"},
        "LL": {"infiltration_rate": 0.05, "mud_susceptibility": 0.98, "name": "Eocene plastic clay"},
        "OL": {"infiltration_rate": 0.08, "mud_susceptibility": 0.95, "name": "Oligocene clay"},
        "PL": {"infiltration_rate": 0.10, "mud_susceptibility": 0.90, "name": "Paleocene clay"},
        "PS": {"infiltration_rate": 0.60, "mud_susceptibility": 0.40, "name": "Paleocene greensand"},
        "RL": {"infiltration_rate": 0.08, "mud_susceptibility": 0.95, "name": "Eocene Røsnæs clay"},
        "SL": {"infiltration_rate": 0.12, "mud_susceptibility": 0.88, "name": "Eocene Søvind marl"},
        "ED": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Eocene diatomite"},
        "EE": {"infiltration_rate": 0.35, "mud_susceptibility": 0.60, "name": "Eocene volcanic ash"},
        "GC": {"infiltration_rate": 0.25, "mud_susceptibility": 0.70, "name": "Brown coal"},
        "GV": {"infiltration_rate": 0.35, "mud_susceptibility": 0.60, "name": "Alternating Tertiary layers"},
        "PKV": {"infiltration_rate": 0.30, "mud_susceptibility": 0.65, "name": "Pre-Quaternary layers"},

        # Special/Other Layers
        "BY": {"infiltration_rate": 0.05, "mud_susceptibility": 0.10, "name": "Town/Urban"},
        "SØ": {"infiltration_rate": 0.00, "mud_susceptibility": 0.00, "name": "Freshwater/Lake"},
        "HAV": {"infiltration_rate": 0.00, "mud_susceptibility": 0.00, "name": "Sea"},
        "TA": {"infiltration_rate": 0.05, "mud_susceptibility": 0.10, "name": "Technical construction"},
        "RÅ": {"infiltration_rate": 0.50, "mud_susceptibility": 0.45, "name": "Pit"},
        "LRÅ": {"infiltration_rate": 0.50, "mud_susceptibility": 0.45, "name": "Abandoned pit"},
        "LSL": {"infiltration_rate": 0.30, "mud_susceptibility": 0.70, "name": "Landslide"},
        "O": {"infiltration_rate": 0.40, "mud_susceptibility": 0.55, "name": "Landfill"},
        "X": {"infiltration_rate": 0.50, "mud_susceptibility": 0.50, "name": "Unknown"},
        "IA": {"infiltration_rate": 0.50, "mud_susceptibility": 0.50, "name": "No access"},
    })

    def get_properties(self, soil_code: str) -> Dict[str, float]:
        """Get properties for a soil code, with fallback to defaults"""
        return self.properties.get(soil_code, {
            "infiltration_rate": 0.50,
            "mud_susceptibility": 0.50,
            "name": f"Unknown ({soil_code})"
        })


@dataclass
class SimulationParams:
    """Parameters for rain and flood simulation"""
    # Rain scenarios (mm per hour, roskidle can change these or add more test cases)
    rain_scenarios: Dict[str, float] = field(default_factory=lambda: {
        "light": 2.5,  # Light rain
        "moderate": 7.5,  # Moderate rain
        "heavy": 15.0,  # Heavy rain
        "extreme": 30.0,  # Extreme cloudburst (skybrud)
        "catastrophic": 50.0  # Catastrophic event
    })

    # Simulation duration in hours
    simulation_duration_hours: float = 4.0

    # Time step in minutes
    time_step_minutes: float = 5.0

    # Minimum water depth to consider as flooding (meters)
    flood_threshold_m: float = 0.05

    # Critical flood depth (meters)
    critical_flood_depth_m: float = 0.15

    # Flow accumulation parameters
    manning_coefficient: float = 0.035  # Roughness for grass/soil

    # Grid resolution for analysis (meters)
    analysis_resolution_m: float = 2.0


@dataclass
class ZoneWeights:
    """Priority weights for different festival zones"""
    weights: Dict[str, float] = field(default_factory=lambda: {
        "main_stage": 1.0,  # Highest priority
        "stage": 0.95,
        "food_court": 0.90,
        "camping": 0.85,
        "tent": 0.85,
        "pathway": 0.80,
        "service": 0.75,
        "parking": 0.60,
        "storage": 0.50,
        "other": 0.70,
    })

    def get_weight(self, zone_type: str) -> float:
        """Get priority weight for a zone type"""
        zone_lower = zone_type.lower() if zone_type else "other"
        for key, weight in self.weights.items():
            if key in zone_lower:
                return weight
        return self.weights["other"]


# Default instances
PATHS = DataPaths()
SOIL = SoilProperties()
SIM_PARAMS = SimulationParams()
ZONE_WEIGHTS = ZoneWeights()

# Coordinate Reference System
CRS_UTM32 = "EPSG:25832"  # UTM Zone 32N - ETRS89 (Danish standard)
CRS_WGS84 = "EPSG:4326"  # WGS84 for web mapping

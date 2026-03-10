"""
Data Loading Module
Handles loading and preprocessing of all geospatial data sources.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box, Polygon
import fiona

from config.settings import PATHS, CRS_UTM32

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Unified data loader for all Roskilde Festival geospatial data.
    """

    def __init__(self, paths: Optional[object] = None):
        """
        Initialize the data loader.

        Args:
            paths: DataPaths configuration object
        """
        self.paths = paths or PATHS
        self._validate_paths()

    def _validate_paths(self):
        """Validate that required paths exist"""
        warnings = []

        if not self.paths.festival_layout.exists():
            warnings.append(f"Festival layout not found: {self.paths.festival_layout}")
        if not self.paths.geodanmark_gpkg.exists():
            warnings.append(f"GeoDanmark file not found: {self.paths.geodanmark_gpkg}")
        if not self.paths.dtm_folder.exists():
            warnings.append(f"DTM folder not found: {self.paths.dtm_folder}")
        if not self.paths.soil_shapefile_folder.exists():
            warnings.append(f"Soil shapefile folder not found: {self.paths.soil_shapefile_folder}")

        for w in warnings:
            logger.warning(w)

    # =========================================================================
    # FESTIVAL LAYOUT
    # =========================================================================

    def load_festival_layout(self) -> gpd.GeoDataFrame:
        """
        Load the festival layout GeoJSON file.

        Returns:
            GeoDataFrame with festival zones
        """
        logger.info(f"Loading festival layout from: {self.paths.festival_layout}")

        gdf = gpd.read_file(self.paths.festival_layout)

        if gdf.crs is None:
            logger.warning("Festival layout has no CRS, assuming UTM32N")
            gdf.set_crs(CRS_UTM32, inplace=True)
        elif gdf.crs != CRS_UTM32:
            logger.info(f"Reprojecting festival layout from {gdf.crs} to {CRS_UTM32}")
            gdf = gdf.to_crs(CRS_UTM32)

        required_cols = ['name', 'zone_type']
        for col in required_cols:
            if col not in gdf.columns:
                logger.warning(f"Missing column '{col}' in festival layout")

        gdf['area_m2'] = gdf.geometry.area
        gdf['area_ha'] = gdf['area_m2'] / 10000

        logger.info(f"Loaded {len(gdf)} festival zones, total area: {gdf['area_ha'].sum():.2f} ha")

        return gdf

    def get_festival_bounds(self, buffer_m: float = 100) -> Tuple[float, float, float, float]:
        """
        Get the bounding box of the festival area with optional buffer.

        Args:
            buffer_m: Buffer distance in meters

        Returns:
            Tuple of (minx, miny, maxx, maxy)
        """
        gdf = self.load_festival_layout()
        bounds = gdf.total_bounds

        return (
            bounds[0] - buffer_m,
            bounds[1] - buffer_m,
            bounds[2] + buffer_m,
            bounds[3] + buffer_m
        )

    # =========================================================================
    # GEODANMARK INFRASTRUCTURE
    # =========================================================================

    def load_geodanmark_layers(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Load all relevant layers from the GeoDanmark GeoPackage.

        Returns:
            Dictionary of layer name -> GeoDataFrame
        """
        logger.info(f"Loading GeoDanmark from: {self.paths.geodanmark_gpkg}")

        layers = {}
        available_layers = fiona.listlayers(str(self.paths.geodanmark_gpkg))

        logger.info(f"Available layers: {available_layers}")

        for layer_name in available_layers:
            try:
                gdf = gpd.read_file(self.paths.geodanmark_gpkg, layer=layer_name)

                if gdf.crs and gdf.crs != CRS_UTM32:
                    gdf = gdf.to_crs(CRS_UTM32)

                layers[layer_name] = gdf
                logger.info(f"  Loaded layer '{layer_name}': {len(gdf)} features")

            except Exception as e:
                logger.warning(f"  Could not load layer '{layer_name}': {e}")

        return layers

    def get_existing_infrastructure(self, bounds: Optional[Tuple] = None) -> gpd.GeoDataFrame:
        """
        Extract existing infrastructure that affects water flow (roads, buildings, etc.)

        Args:
            bounds: Optional bounding box to clip data

        Returns:
            GeoDataFrame of infrastructure features
        """
        layers = self.load_geodanmark_layers()

        infrastructure_types = ['bygning', 'vej', 'building', 'road', 'vandloeb', 'soe']

        infrastructure = []
        for name, gdf in layers.items():
            name_lower = name.lower()
            if any(t in name_lower for t in infrastructure_types):
                gdf = gdf.copy()
                gdf['layer_source'] = name
                infrastructure.append(gdf)

        if not infrastructure:
            logger.warning("No infrastructure layers found")
            return gpd.GeoDataFrame()

        combined = gpd.GeoDataFrame(
            pd.concat(infrastructure, ignore_index=True),
            crs=CRS_UTM32
        )

        if bounds:
            bbox = box(*bounds)
            combined = combined[combined.intersects(bbox)]

        return combined

    # =========================================================================
    # DIGITAL TERRAIN MODEL (DTM)
    # =========================================================================

    def list_dtm_tiles(self) -> List[Path]:
        """List all DTM GeoTIFF tiles"""
        if not self.paths.dtm_folder.exists():
            logger.error(f"DTM folder does not exist: {self.paths.dtm_folder}")
            return []

        tiles = list(self.paths.dtm_folder.glob("DTM_1km_*.tif"))
        logger.info(f"Found {len(tiles)} DTM tiles")
        return sorted(tiles)

    def load_dtm_mosaic(
            self,
            bounds: Optional[Tuple] = None,
            target_resolution: Optional[float] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Load and merge DTM tiles into a single mosaic.

        Args:
            bounds: Optional bounding box (minx, miny, maxx, maxy) to clip
            target_resolution: Optional target resolution in meters for resampling

        Returns:
            Tuple of (elevation_array, metadata_dict)
        """
        tiles = self.list_dtm_tiles()

        if not tiles:
            raise FileNotFoundError("No DTM tiles found")

        logger.info(f"Requested bounds: {bounds}")

        if bounds:
            filtered_tiles = []
            bbox = box(*bounds)

            logger.info(f"Checking {len(tiles)} tiles for intersection with bounds...")

            for tile_path in tiles:
                with rasterio.open(tile_path) as src:
                    tile_bounds = src.bounds
                    tile_box = box(*tile_bounds)
                    intersects = tile_box.intersects(bbox)

                    if len(filtered_tiles) < 3 or intersects:
                        logger.info(f"  {tile_path.name}: E {tile_bounds.left:.0f}-{tile_bounds.right:.0f}, "
                                    f"N {tile_bounds.bottom:.0f}-{tile_bounds.top:.0f} "
                                    f"{'✓ INTERSECTS' if intersects else ''}")

                    if intersects:
                        filtered_tiles.append(tile_path)

            tiles = filtered_tiles
            logger.info(f"Filtered to {len(tiles)} tiles intersecting bounds")

            if len(tiles) == 0:
                logger.error("=" * 60)
                logger.error("NO DTM TILES INTERSECT THE FESTIVAL AREA!")
                logger.error("=" * 60)
                logger.error(f"Festival bounds: E {bounds[0]:.0f}-{bounds[2]:.0f}, N {bounds[1]:.0f}-{bounds[3]:.0f}")

                all_tiles = self.list_dtm_tiles()
                if all_tiles:
                    with rasterio.open(all_tiles[0]) as src:
                        first_bounds = src.bounds
                    with rasterio.open(all_tiles[-1]) as src:
                        last_bounds = src.bounds
                    logger.error(f"First tile covers: E {first_bounds.left:.0f}-{first_bounds.right:.0f}, "
                                 f"N {first_bounds.bottom:.0f}-{first_bounds.top:.0f}")
                    logger.error(f"Last tile covers: E {last_bounds.left:.0f}-{last_bounds.right:.0f}, "
                                 f"N {last_bounds.bottom:.0f}-{last_bounds.top:.0f}")
                    logger.error("")
                    logger.error("The DTM tiles are in a DIFFERENT LOCATION than the festival GeoJSON!")
                    logger.error("Please verify:")
                    logger.error("  1. Both use the same CRS (EPSG:25832)")
                    logger.error("  2. You have the correct DTM tiles for the Roskilde area")
                    logger.error("  3. Run 'python diagnose_dtm_deep.py' for detailed analysis")

        if not tiles:
            raise ValueError("No DTM tiles intersect the specified bounds")

        src_files = [rasterio.open(t) for t in tiles]

        try:
            mosaic, out_transform = merge(src_files)

            out_meta = src_files[0].meta.copy()
            out_meta.update({
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": out_transform,
                "crs": CRS_UTM32
            })

            elevation = mosaic[0]

            if bounds:
                minx, miny, maxx, maxy = bounds

                rows, cols = elevation.shape
                res_x = out_transform[0]
                res_y = -out_transform[4]  # Negative because y decreases
                origin_x = out_transform[2]
                origin_y = out_transform[5]

                col_start = max(0, int((minx - origin_x) / res_x))
                col_end = min(cols, int((maxx - origin_x) / res_x))
                row_start = max(0, int((origin_y - maxy) / res_y))
                row_end = min(rows, int((origin_y - miny) / res_y))

                elevation = elevation[row_start:row_end, col_start:col_end]

                new_origin_x = origin_x + col_start * res_x
                new_origin_y = origin_y - row_start * res_y
                out_transform = rasterio.Affine(
                    res_x, 0, new_origin_x,
                    0, -res_y, new_origin_y
                )
                out_meta.update({
                    "height": elevation.shape[0],
                    "width": elevation.shape[1],
                    "transform": out_transform
                })

            if target_resolution and target_resolution != abs(out_transform[0]):
                elevation, out_meta = self._resample_raster(
                    elevation, out_meta, target_resolution
                )

            metadata = {
                "transform": out_transform,
                "crs": CRS_UTM32,
                "shape": elevation.shape,
                "resolution": abs(out_transform[0]),
                "bounds": (
                    out_transform[2],
                    out_transform[5] - elevation.shape[0] * abs(out_transform[4]),
                    out_transform[2] + elevation.shape[1] * out_transform[0],
                    out_transform[5]
                )
            }

            logger.info(f"Loaded DTM mosaic: shape={elevation.shape}, resolution={metadata['resolution']}m")

            return elevation, metadata

        finally:
            for src in src_files:
                src.close()

    def _resample_raster(
            self,
            data: np.ndarray,
            meta: dict,
            target_resolution: float
    ) -> Tuple[np.ndarray, dict]:
        """Resample raster to target resolution"""
        from scipy.ndimage import zoom

        current_res = abs(meta['transform'][0])
        scale_factor = current_res / target_resolution

        resampled = zoom(data, scale_factor, order=1)  # Bilinear

        new_transform = rasterio.Affine(
            target_resolution, 0, meta['transform'][2],
            0, -target_resolution, meta['transform'][5]
        )

        meta.update({
            'height': resampled.shape[0],
            'width': resampled.shape[1],
            'transform': new_transform
        })

        return resampled, meta

    # =========================================================================
    # SOIL DATA (GEUS JORDARTSKORT)
    # =========================================================================

    def load_soil_data(self, bounds: Optional[Tuple] = None) -> gpd.GeoDataFrame:
        """
        Load soil type data from GEUS Jordartskort shapefile.

        Args:
            bounds: Optional bounding box to clip data

        Returns:
            GeoDataFrame with soil polygons and type codes
        """
        soil_folder = self.paths.soil_shapefile_folder

        if not soil_folder.exists():
            logger.error(f"Soil data folder not found: {soil_folder}")
            raise FileNotFoundError(f"Soil folder not found: {soil_folder}")

        shapefiles = list(soil_folder.glob("*.shp"))

        if not shapefiles:
            shapefiles = list(soil_folder.glob("**/*.shp"))

        if not shapefiles:
            raise FileNotFoundError(f"No shapefiles found in {soil_folder}")

        shapefile_path = shapefiles[0]
        logger.info(f"Loading soil data from: {shapefile_path}")

        gdf = gpd.read_file(shapefile_path)

        if gdf.crs and gdf.crs != CRS_UTM32:
            gdf = gdf.to_crs(CRS_UTM32)

        # Common column names in Danish geological data
        possible_cols = ['TSYM', 'JORDART', 'JORD', 'TSYMBOL', 'SYM', 'TYPE', 'KODE']
        soil_col = None

        for col in possible_cols:
            if col in gdf.columns:
                soil_col = col
                break

        if soil_col:
            gdf['soil_code'] = gdf[soil_col]
        else:
            str_cols = gdf.select_dtypes(include=['object']).columns
            if len(str_cols) > 0:
                gdf['soil_code'] = gdf[str_cols[0]]
                logger.warning(f"Using column '{str_cols[0]}' as soil code")
            else:
                gdf['soil_code'] = 'X'

        if bounds:
            bbox = box(*bounds)
            gdf = gdf[gdf.intersects(bbox)].copy()
            gdf = gpd.clip(gdf, bbox)

        logger.info(f"Loaded {len(gdf)} soil polygons")
        logger.info(f"Soil types found: {gdf['soil_code'].unique()}")

        return gdf

    # =========================================================================
    # POINT CLOUD DATA (LiDAR)
    # =========================================================================

    def list_pointcloud_files(self) -> List[Path]:
        """List all LiDAR point cloud files"""
        if not self.paths.pointcloud_folder.exists():
            logger.error(f"Point cloud folder does not exist: {self.paths.pointcloud_folder}")
            return []

        laz_files = list(self.paths.pointcloud_folder.glob("PUNKTSKY_1km_*.laz"))
        logger.info(f"Found {len(laz_files)} LAZ files")
        return sorted(laz_files)

    def load_pointcloud_sample(self, file_path: Path, sample_rate: float = 0.1) -> np.ndarray:
        """
        Load a sample of points from a LAZ file.
        Requires laspy library.

        Args:
            file_path: Path to LAZ file
            sample_rate: Fraction of points to load (0.0-1.0)

        Returns:
            Array of [x, y, z] coordinates
        """
        try:
            import laspy
        except ImportError:
            logger.error("laspy library required for point cloud processing")
            raise ImportError("Install laspy: pip install laspy[lazrs]")

        logger.info(f"Loading point cloud: {file_path}")

        with laspy.open(file_path) as las:
            point_count = las.header.point_count
            sample_count = int(point_count * sample_rate)

            points = las.read()

            if sample_rate < 1.0:
                indices = np.random.choice(point_count, sample_count, replace=False)
                x = points.x[indices]
                y = points.y[indices]
                z = points.z[indices]
            else:
                x = points.x
                y = points.y
                z = points.z

            coords = np.column_stack([x, y, z])

        logger.info(f"Loaded {len(coords)} points (sampled from {point_count})")

        return coords


import pandas as pd
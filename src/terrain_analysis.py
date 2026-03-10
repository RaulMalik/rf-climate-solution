"""
Terrain Analysis Module
Computes terrain derivatives for hydrological analysis.
"""

import logging
from typing import Tuple, Optional
import numpy as np
from scipy import ndimage
from scipy.ndimage import generic_filter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TerrainAnalyzer:
    """Analyzes terrain for hydrological characteristics."""

    def __init__(self, elevation: np.ndarray, resolution: float, nodata: float = -9999):
        self.elevation = elevation.astype(np.float64)
        self.resolution = resolution
        self.nodata = nodata
        self.shape = elevation.shape

        self.valid_mask = ~np.isnan(elevation) & (elevation != nodata)
        self.elevation_clean = np.where(self.valid_mask, self.elevation, np.nan)

        self._slope = None
        self._aspect = None
        self._flow_direction = None
        self._flow_accumulation = None
        self._curvature = None
        self._twi = None

        logger.info(f"TerrainAnalyzer initialized: shape={self.shape}, resolution={resolution}m")

    def compute_slope(self) -> np.ndarray:
        """Compute slope in degrees using Horn's method."""
        if self._slope is not None:
            return self._slope

        logger.info("Computing slope...")

        kernel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ]) / (8 * self.resolution)

        kernel_y = np.array([
            [1, 2, 1],
            [0, 0, 0],
            [-1, -2, -1]
        ]) / (8 * self.resolution)

        dzdx = ndimage.convolve(self.elevation_clean, kernel_x, mode='constant', cval=np.nan)
        dzdy = ndimage.convolve(self.elevation_clean, kernel_y, mode='constant', cval=np.nan)

        slope_rad = np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
        self._slope = np.degrees(slope_rad)

        self._slope = np.where(self.valid_mask, self._slope, np.nan)

        logger.info(f"Slope computed: min={np.nanmin(self._slope):.2f}°, max={np.nanmax(self._slope):.2f}°")

        return self._slope

    def compute_aspect(self) -> np.ndarray:
        """Compute aspect (direction of steepest descent) in degrees."""
        if self._aspect is not None:
            return self._aspect

        logger.info("Computing aspect...")

        kernel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ]) / (8 * self.resolution)

        kernel_y = np.array([
            [1, 2, 1],
            [0, 0, 0],
            [-1, -2, -1]
        ]) / (8 * self.resolution)

        dzdx = ndimage.convolve(self.elevation_clean, kernel_x, mode='constant', cval=np.nan)
        dzdy = ndimage.convolve(self.elevation_clean, kernel_y, mode='constant', cval=np.nan)

        aspect_rad = np.arctan2(-dzdx, dzdy)
        self._aspect = np.degrees(aspect_rad)

        self._aspect = np.where(self._aspect < 0, self._aspect + 360, self._aspect)

        flat_mask = (np.abs(dzdx) < 1e-10) & (np.abs(dzdy) < 1e-10)
        self._aspect = np.where(flat_mask, -1, self._aspect)

        self._aspect = np.where(self.valid_mask, self._aspect, np.nan)

        return self._aspect

    def compute_curvature(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute profile, plan, and total curvature."""
        if self._curvature is not None:
            return self._curvature

        logger.info("Computing curvature...")

        z = self.elevation_clean
        res = self.resolution

        dzdx = np.gradient(z, res, axis=1)
        dzdy = np.gradient(z, res, axis=0)

        d2zdx2 = np.gradient(dzdx, res, axis=1)
        d2zdy2 = np.gradient(dzdy, res, axis=0)
        d2zdxdy = np.gradient(dzdx, res, axis=0)

        p = dzdx ** 2 + dzdy ** 2
        q = p + 1

        with np.errstate(invalid='ignore', divide='ignore'):
            profile = -((d2zdx2 * dzdx ** 2 + 2 * d2zdxdy * dzdx * dzdy + d2zdy2 * dzdy ** 2) /
                        (p * np.sqrt(q ** 3)))

        with np.errstate(invalid='ignore', divide='ignore'):
            plan = ((d2zdy2 * dzdx ** 2 - 2 * d2zdxdy * dzdx * dzdy + d2zdx2 * dzdy ** 2) /
                    (p * np.sqrt(q)))

        total = -(d2zdx2 + d2zdy2) / 2

        profile = np.where(self.valid_mask, profile, np.nan)
        plan = np.where(self.valid_mask, plan, np.nan)
        total = np.where(self.valid_mask, total, np.nan)

        self._curvature = (profile, plan, total)

        return self._curvature

    def compute_flow_direction(self) -> np.ndarray:
        """Compute flow direction using D8 algorithm."""
        if self._flow_direction is not None:
            return self._flow_direction

        logger.info("Computing flow direction (D8)...")

        rows, cols = self.shape
        flow_dir = np.zeros(self.shape, dtype=np.uint8)

        neighbors = [
            (1, 0, 1, 1.0),
            (2, 1, 1, 1.414),
            (4, 1, 0, 1.0),
            (8, 1, -1, 1.414),
            (16, 0, -1, 1.0),
            (32, -1, -1, 1.414),
            (64, -1, 0, 1.0),
            (128, -1, 1, 1.414),
        ]

        z = self.elevation_clean.copy()

        z = self._fill_depressions(z)

        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                if not self.valid_mask[i, j]:
                    continue

                center_elev = z[i, j]
                max_drop = 0
                max_dir = 0

                for dir_code, di, dj, dist in neighbors:
                    ni, nj = i + di, j + dj

                    if 0 <= ni < rows and 0 <= nj < cols and self.valid_mask[ni, nj]:
                        neighbor_elev = z[ni, nj]
                        drop = (center_elev - neighbor_elev) / (dist * self.resolution)

                        if drop > max_drop:
                            max_drop = drop
                            max_dir = dir_code

                flow_dir[i, j] = max_dir if max_dir > 0 else 0

        self._flow_direction = flow_dir

        logger.info("Flow direction computed")

        return self._flow_direction

    def _fill_depressions(self, elevation: np.ndarray, max_depth: float = 0.5) -> np.ndarray:
        z = elevation.copy()
        rows, cols = z.shape

        changed = True
        iterations = 0
        max_iterations = 100

        while changed and iterations < max_iterations:
            changed = False
            iterations += 1

            for i in range(1, rows - 1):
                for j in range(1, cols - 1):
                    if np.isnan(z[i, j]):
                        continue

                    neighbors = [
                        z[i - 1, j - 1], z[i - 1, j], z[i - 1, j + 1],
                        z[i, j - 1], z[i, j + 1],
                        z[i + 1, j - 1], z[i + 1, j], z[i + 1, j + 1]
                    ]
                    valid_neighbors = [n for n in neighbors if not np.isnan(n)]

                    if valid_neighbors:
                        min_neighbor = min(valid_neighbors)

                        if z[i, j] < min_neighbor:
                            fill_elev = min_neighbor + 0.001
                            if fill_elev - z[i, j] <= max_depth:
                                z[i, j] = fill_elev
                                changed = True

        logger.debug(f"Depression filling completed in {iterations} iterations")

        return z

    def compute_flow_accumulation(self) -> np.ndarray:
        """Compute flow accumulation (number of upstream cells)."""
        if self._flow_accumulation is not None:
            return self._flow_accumulation

        logger.info("Computing flow accumulation...")

        flow_dir = self.compute_flow_direction()

        rows, cols = self.shape
        accumulation = np.ones(self.shape, dtype=np.float64)

        accumulation = np.where(self.valid_mask, accumulation, 0)

        dir_offsets = {
            1: (0, 1),
            2: (1, 1),
            4: (1, 0),
            8: (1, -1),
            16: (0, -1),
            32: (-1, -1),
            64: (-1, 0),
            128: (-1, 1),
        }

        inflow = {(i, j): [] for i in range(rows) for j in range(cols)}

        for i in range(rows):
            for j in range(cols):
                dir_code = flow_dir[i, j]
                if dir_code in dir_offsets:
                    di, dj = dir_offsets[dir_code]
                    ni, nj = i + di, j + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        inflow[(ni, nj)].append((i, j))

        in_degree = np.zeros(self.shape, dtype=int)
        for i in range(rows):
            for j in range(cols):
                dir_code = flow_dir[i, j]
                if dir_code in dir_offsets:
                    di, dj = dir_offsets[dir_code]
                    ni, nj = i + di, j + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        in_degree[ni, nj] += 1

        queue = []
        for i in range(rows):
            for j in range(cols):
                if in_degree[i, j] == 0 and self.valid_mask[i, j]:
                    queue.append((i, j))

        while queue:
            i, j = queue.pop(0)

            dir_code = flow_dir[i, j]
            if dir_code in dir_offsets:
                di, dj = dir_offsets[dir_code]
                ni, nj = i + di, j + dj

                if 0 <= ni < rows and 0 <= nj < cols:
                    accumulation[ni, nj] += accumulation[i, j]
                    in_degree[ni, nj] -= 1

                    if in_degree[ni, nj] == 0:
                        queue.append((ni, nj))

        self._flow_accumulation = accumulation

        logger.info(f"Flow accumulation computed: max={np.nanmax(accumulation):.0f} cells")

        return self._flow_accumulation

    def compute_twi(self) -> np.ndarray:
        """Compute Topographic Wetness Index."""
        if self._twi is not None:
            return self._twi

        logger.info("Computing Topographic Wetness Index...")

        slope = self.compute_slope()
        flow_acc = self.compute_flow_accumulation()

        cell_area = self.resolution ** 2
        specific_area = flow_acc * cell_area / self.resolution

        slope_rad = np.radians(slope)
        tan_slope = np.tan(slope_rad)
        tan_slope = np.maximum(tan_slope, 0.001)

        with np.errstate(invalid='ignore', divide='ignore'):
            twi = np.log(specific_area / tan_slope)

        twi = np.where(self.valid_mask, twi, np.nan)
        twi = np.clip(twi, 0, 25)

        self._twi = twi

        logger.info(f"TWI computed: min={np.nanmin(twi):.2f}, max={np.nanmax(twi):.2f}")

        return self._twi

    def identify_depressions(self, min_depth: float = 0.1, min_area_m2: float = 10) -> np.ndarray:
        """Identify local depressions (potential ponding areas)."""
        logger.info("Identifying depressions...")

        z = self.elevation_clean

        from scipy.ndimage import minimum_filter, label

        footprint_size = max(3, int(np.sqrt(min_area_m2) / self.resolution))
        if footprint_size % 2 == 0:
            footprint_size += 1

        local_min = minimum_filter(z, size=footprint_size)

        is_depression = (z == local_min) & (z < np.nanpercentile(z, 90))

        avg_filter = ndimage.uniform_filter(z, size=footprint_size)
        depth = avg_filter - z
        is_depression = is_depression & (depth >= min_depth)

        labeled, num_features = label(is_depression)

        cell_area = self.resolution ** 2
        min_cells = min_area_m2 / cell_area

        for region_id in range(1, num_features + 1):
            region_size = np.sum(labeled == region_id)
            if region_size < min_cells:
                labeled[labeled == region_id] = 0

        labeled, num_features = label(labeled > 0)

        logger.info(f"Found {num_features} depressions")

        return labeled

    def trace_flow_path(self, start_row: int, start_col: int, max_length: int = 10000) -> np.ndarray:
        """Trace a flow path from a starting point."""
        flow_dir = self.compute_flow_direction()

        dir_offsets = {
            1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
            16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1),
        }

        path = [(start_row, start_col)]
        i, j = start_row, start_col

        for _ in range(max_length):
            dir_code = flow_dir[i, j]

            if dir_code not in dir_offsets:
                break

            di, dj = dir_offsets[dir_code]
            ni, nj = i + di, j + dj

            if not (0 <= ni < self.shape[0] and 0 <= nj < self.shape[1]):
                break

            if (ni, nj) in path:
                break

            path.append((ni, nj))
            i, j = ni, nj

        return np.array(path)

    def get_terrain_summary(self) -> dict:
        """Get summary statistics for all terrain derivatives."""
        slope = self.compute_slope()
        twi = self.compute_twi()
        flow_acc = self.compute_flow_accumulation()

        return {
            "elevation": {
                "min": float(np.nanmin(self.elevation_clean)),
                "max": float(np.nanmax(self.elevation_clean)),
                "mean": float(np.nanmean(self.elevation_clean)),
                "std": float(np.nanstd(self.elevation_clean)),
            },
            "slope": {
                "min": float(np.nanmin(slope)),
                "max": float(np.nanmax(slope)),
                "mean": float(np.nanmean(slope)),
            },
            "twi": {
                "min": float(np.nanmin(twi)),
                "max": float(np.nanmax(twi)),
                "mean": float(np.nanmean(twi)),
            },
            "flow_accumulation": {
                "max": float(np.nanmax(flow_acc)),
                "mean": float(np.nanmean(flow_acc)),
            },
            "resolution_m": self.resolution,
            "shape": self.shape,
            "valid_cells": int(np.sum(self.valid_mask)),
        }
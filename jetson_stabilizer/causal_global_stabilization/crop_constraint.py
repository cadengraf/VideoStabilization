"""Crop-budget projection and source-valid output geometry."""

from __future__ import annotations

from math import log
from typing import Tuple

import cv2
import numpy as np

from ..config import StabilizerConfig
from .transform_geometry import centered_params, matrix_from_centered_params


class AdaptiveCrop:
    """Project a requested correction into the configured crop budget."""

    def __init__(self, config: StabilizerConfig, frame_size: Tuple[int, int]):
        self.config = config.crop
        self.frame_size = frame_size
        self.zoom = self.config.min_zoom
        self.correction_fraction = 1.0

    def reset(self) -> None:
        self.zoom = self.config.min_zoom
        self.correction_fraction = 1.0

    def update(
        self,
        correction: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray, float]:
        available_zoom = (
            self.config.max_zoom if self.config.adaptive else self.config.min_zoom
        )
        if self.config.constrain_correction:
            params = centered_params(correction, self.frame_size)
            fraction = self._maximum_scalar_fraction(params, available_zoom)
            correction = matrix_from_centered_params(
                params * fraction,
                self.frame_size,
            )
            self.correction_fraction = fraction
        else:
            self.correction_fraction = 1.0
        target = self.config.min_zoom
        if self.config.adaptive:
            target = self._required_zoom(correction)
        if target > self.zoom:
            self.zoom = target
        else:
            self.zoom += self.config.release_rate * (target - self.zoom)

        warp = self._zoom_matrix(self.zoom) @ correction
        return warp, self.zoom, correction, self.valid_ratio(warp)

    def _required_zoom(self, correction: np.ndarray) -> float:
        low = self.config.min_zoom
        high = self.config.max_zoom
        if self._is_feasible(self._zoom_matrix(low) @ correction):
            return low
        if not self._is_feasible(self._zoom_matrix(high) @ correction):
            return high
        for _ in range(14):
            middle = 0.5 * (low + high)
            if self._is_feasible(self._zoom_matrix(middle) @ correction):
                high = middle
            else:
                low = middle
        return high

    def _maximum_scalar_fraction(
        self,
        params: np.ndarray,
        available_zoom: float,
    ) -> float:
        full = matrix_from_centered_params(params, self.frame_size)
        if self._is_feasible(self._zoom_matrix(available_zoom) @ full):
            return 1.0
        low = 0.0
        high = 1.0
        for _ in range(14):
            middle = 0.5 * (low + high)
            candidate = matrix_from_centered_params(params * middle, self.frame_size)
            if self._is_feasible(self._zoom_matrix(available_zoom) @ candidate):
                low = middle
            else:
                high = middle
        return low

    def _zoom_matrix(self, zoom: float) -> np.ndarray:
        params = np.array([0.0, 0.0, 0.0, log(zoom)], dtype=np.float64)
        return matrix_from_centered_params(params, self.frame_size)

    def _source_polygon(self, padding: float = 0.0) -> np.ndarray:
        width, height = self.frame_size
        return np.array(
            [
                [padding, padding],
                [width - padding, padding],
                [width - padding, height - padding],
                [padding, height - padding],
            ],
            dtype=np.float32,
        )

    def _output_polygon(self) -> np.ndarray:
        return self._source_polygon(0.0)

    @staticmethod
    def _transform_polygon(polygon: np.ndarray, warp: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(
            polygon.reshape(1, -1, 2),
            warp.astype(np.float32),
        ).reshape(-1, 2)

    def _is_feasible(self, warp: np.ndarray) -> bool:
        transformed = self._transform_polygon(
            self._source_polygon(self.config.padding_pixels),
            warp,
        )
        output = self._output_polygon()
        for point in output:
            if cv2.pointPolygonTest(transformed, tuple(map(float, point)), False) < 0:
                return False
        return True

    def valid_ratio(self, warp: np.ndarray) -> float:
        transformed = self._transform_polygon(self._source_polygon(), warp)
        output = self._output_polygon()
        area, _ = cv2.intersectConvexConvex(transformed, output)
        width, height = self.frame_size
        return float(np.clip(area / max(width * height, 1), 0.0, 1.0))

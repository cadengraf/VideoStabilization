"""Crop-budget projection and source-valid output geometry."""

from __future__ import annotations

from math import log
from typing import Tuple

import cv2
import numpy as np

from ..config import StabilizerConfig
from .transform_geometry import centered_params, matrix_from_centered_params
from .quality_zoom import next_zoom


class AdaptiveCrop:
    """Project a requested correction into the configured crop budget."""

    def __init__(self, config: StabilizerConfig, frame_size: Tuple[int, int]):
        self.config = config.crop
        self.frame_size = frame_size
        self.zoom = self.config.min_zoom
        self.correction_fraction = 1.0
        self.uniform_fraction = 1.0
        self.rotation_fraction = 1.0
        self.translation_fraction = 1.0

    def reset(self) -> None:
        self.zoom = self.config.min_zoom
        self.correction_fraction = 1.0
        self.uniform_fraction = 1.0
        self.rotation_fraction = 1.0
        self.translation_fraction = 1.0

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
            self.uniform_fraction = fraction
            if self.config.smooth_rotation_fraction:
                projected = self._slew_rotation_fraction(params, available_zoom, fraction)
            elif (
                self.config.rotation_priority
                and fraction < 1.0
                and abs(np.degrees(params[2])) >= self.config.rotation_priority_min_degrees
            ):
                projected = self._rotation_first_params(params, available_zoom, fraction)
            else:
                projected = params * fraction
                self.rotation_fraction = fraction
                self.translation_fraction = fraction
            correction = matrix_from_centered_params(
                projected,
                self.frame_size,
            )
            self.correction_fraction = min(self.rotation_fraction, self.translation_fraction)
        else:
            self.correction_fraction = 1.0
            self.uniform_fraction = 1.0
            self.rotation_fraction = 1.0
            self.translation_fraction = 1.0
        target = self.config.min_zoom
        if self.config.adaptive:
            target = self._required_zoom(correction)
        if self.config.temporal_fill and self.config.temporal_fill_zoom_cap > 0:
            target = min(target, self.config.temporal_fill_zoom_cap)
        if self.config.zoom_attack_step > 0 or self.config.zoom_hysteresis > 0:
            self.zoom = next_zoom(
                self.zoom, target, minimum=self.config.min_zoom,
                maximum=self.config.max_zoom,
                hysteresis=self.config.zoom_hysteresis,
                attack_step=self.config.zoom_attack_step or (self.config.max_zoom - self.config.min_zoom),
                release_rate=self.config.release_rate,
            )
        elif target > self.zoom:
            self.zoom = target
        else:
            self.zoom += self.config.release_rate * (target - self.zoom)
        if (self.config.zoom_attack_step > 0 or self.config.zoom_hysteresis > 0) and not self.config.temporal_fill and not self._is_feasible(
            self._zoom_matrix(self.zoom) @ correction
        ):
            self.zoom = target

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
        zoom_matrix = self._zoom_matrix(available_zoom)
        if self._is_feasible(zoom_matrix @ full):
            return 1.0
        if not self.config.cache_fraction:
            low, high = 0.0, 1.0
            for _ in range(14):
                middle = 0.5 * (low + high)
                candidate = matrix_from_centered_params(params * middle, self.frame_size)
                if self._is_feasible(zoom_matrix @ candidate):
                    low = middle
                else:
                    high = middle
            return low
        step = 1.0 / 16384.0
        previous = float(np.clip(self.correction_fraction, 0.0, 1.0))
        def feasible(fraction: float) -> bool:
            candidate = matrix_from_centered_params(params * fraction, self.frame_size)
            return self._is_feasible(zoom_matrix @ candidate)

        if feasible(previous):
            low = previous
            high = min(1.0, previous + step)
            if not feasible(high):
                return low
            high = 1.0
        else:
            high = previous
            low = max(0.0, previous - step)
            if feasible(low):
                return low
            low = 0.0
        while high - low > step:
            middle = 0.5 * (low + high)
            if feasible(middle):
                low = middle
            else:
                high = middle
        return low

    def _rotation_first_params(
        self,
        params: np.ndarray,
        available_zoom: float,
        uniform_fraction: float,
        rotation_fraction: float | None = None,
    ) -> np.ndarray:
        """Keep rotation when translation is what exhausts the crop budget."""
        if rotation_fraction is None and self.config.rotation_priority_strength <= 0.0:
            self.rotation_fraction = uniform_fraction
            self.translation_fraction = uniform_fraction
            return params * uniform_fraction
        angular = params.copy()
        angular[:2] = 0.0
        angular_max = max(
            uniform_fraction,
            self._maximum_scalar_fraction(angular, available_zoom),
        )
        self.rotation_fraction = (
            uniform_fraction + self.config.rotation_priority_strength * (
                angular_max - uniform_fraction
            )
            if rotation_fraction is None
            else min(angular_max, max(uniform_fraction, rotation_fraction))
        )
        fixed = angular * self.rotation_fraction
        translation = params.copy()
        translation[2:] = 0.0
        zoom_matrix = self._zoom_matrix(available_zoom)

        def feasible(fraction: float) -> bool:
            candidate = matrix_from_centered_params(
                fixed + translation * fraction, self.frame_size
            )
            return self._is_feasible(zoom_matrix @ candidate)

        if not feasible(0.0):
            self.rotation_fraction = uniform_fraction
            self.translation_fraction = uniform_fraction
            return params * uniform_fraction
        if feasible(1.0):
            self.translation_fraction = 1.0
        else:
            low, high = 0.0, 1.0
            for _ in range(14):
                middle = 0.5 * (low + high)
                if feasible(middle):
                    low = middle
                else:
                    high = middle
            self.translation_fraction = low
        return fixed + translation * self.translation_fraction

    def _slew_rotation_fraction(
        self,
        params: np.ndarray,
        available_zoom: float,
        uniform_fraction: float,
    ) -> np.ndarray:
        """Limit crop-induced angular jumps without exceeding the fixed border."""
        if abs(np.degrees(params[2])) < self.config.rotation_priority_min_degrees:
            self.rotation_fraction = uniform_fraction
            self.translation_fraction = uniform_fraction
            return params * uniform_fraction

        previous = self.rotation_fraction
        target = float(np.clip(
            uniform_fraction,
            previous - self.config.rotation_fraction_fall_step,
            previous + self.config.rotation_fraction_rise_step,
        ))
        target = min(target, uniform_fraction + self.config.rotation_fraction_max_bonus)
        if target > uniform_fraction + 1e-6:
            return self._rotation_first_params(
                params, available_zoom, uniform_fraction, target
            )
        if target < uniform_fraction - 1e-6:
            projected = params * uniform_fraction
            projected[2:] = params[2:] * target
            candidate = matrix_from_centered_params(projected, self.frame_size)
            if self._is_feasible(self._zoom_matrix(available_zoom) @ candidate):
                self.rotation_fraction = target
                self.translation_fraction = uniform_fraction
                return projected
        self.rotation_fraction = uniform_fraction
        self.translation_fraction = uniform_fraction
        return params * uniform_fraction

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

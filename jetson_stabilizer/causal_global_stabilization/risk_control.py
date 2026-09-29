"""Risk-aware attenuation of harmful global corrections."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..config import StabilizerConfig
from .transform_geometry import centered_params, matrix_from_centered_params, unwrap_near


class RiskAwareCorrection:
    """Attenuate a Sim(2) correction when it increases causal path shock.

    Every candidate is a scalar point on the requested global similarity warp;
    this controller cannot introduce local shear, perspective, or extra zoom.
    """

    def __init__(self, config: StabilizerConfig, frame_size: Tuple[int, int]):
        self.config = config.risk
        self.frame_size = frame_size
        self.diagonal = max(float(np.hypot(*frame_size)), 1.0)
        self.reset()

    def reset(self) -> None:
        self.raw_history: list[np.ndarray] = []
        self.output_history: list[np.ndarray] = []
        self.retention = 1.0
        self.score = 0.0
        self.raw_score = 0.0
        self.active = False
        self.raw_acceleration_px = 0.0
        self.corrected_acceleration_px = 0.0

    def _pixel_pose(
        self,
        pose: np.ndarray,
        reference: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        value = np.asarray(pose, dtype=np.float64).copy()
        if reference is not None:
            value[2] = unwrap_near(value[2], reference[2] / (0.5 * self.diagonal))
        return np.array(
            [
                value[0],
                value[1],
                value[2] * 0.5 * self.diagonal,
                value[3] * 0.5 * self.diagonal,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _acceleration(current: np.ndarray, history: list[np.ndarray]) -> float:
        if len(history) < 2:
            return 0.0
        return float(np.linalg.norm(current - 2.0 * history[-1] + history[-2]))

    def _candidate_pose(
        self,
        raw_matrix: np.ndarray,
        warp_params: np.ndarray,
        retention: float,
    ) -> np.ndarray:
        warp = matrix_from_centered_params(
            warp_params * retention,
            self.frame_size,
        )
        pose = centered_params(warp @ raw_matrix, self.frame_size)
        reference = self.output_history[-1] if self.output_history else None
        return self._pixel_pose(pose, reference)

    def update(
        self,
        requested_warp: np.ndarray,
        raw_pose: np.ndarray,
        turn_intent: float,
        projection_fraction: float,
    ) -> np.ndarray:
        if not self.config.enabled:
            self.active = False
            self.retention = 1.0
            self.score = 0.0
            self.raw_score = 0.0
            self.raw_acceleration_px = 0.0
            self.corrected_acceleration_px = 0.0
            return requested_warp

        raw_reference = self.raw_history[-1] if self.raw_history else None
        raw_value = self._pixel_pose(raw_pose, raw_reference)
        raw_matrix = matrix_from_centered_params(raw_pose, self.frame_size)
        warp_params = centered_params(requested_warp, self.frame_size)
        full_value = self._candidate_pose(raw_matrix, warp_params, 1.0)
        raw_acceleration = self._acceleration(raw_value, self.raw_history)
        full_acceleration = self._acceleration(full_value, self.output_history)
        self.raw_acceleration_px = raw_acceleration
        self.corrected_acceleration_px = full_acceleration

        intent = float(
            np.clip(
                (turn_intent - self.config.minimum_turn_intent)
                / max(1.0 - self.config.minimum_turn_intent, 1e-6),
                0.0,
                1.0,
            )
        )
        excess = max(
            0.0,
            full_acceleration - raw_acceleration - self.config.acceleration_floor_px,
        )
        acceleration_risk = float(
            np.clip(
                excess
                / max(
                    self.config.excess_acceleration_scale
                    * (raw_acceleration + self.config.acceleration_floor_px),
                    1e-6,
                ),
                0.0,
                1.0,
            )
        )
        projection_pressure = float(np.clip(1.0 - projection_fraction, 0.0, 1.0))
        self.raw_score = intent * max(
            acceleration_risk,
            self.config.projection_pressure_weight * projection_pressure,
        )
        score_rate = (
            self.config.score_attack_rate
            if self.raw_score > self.score
            else self.config.score_release_rate
        )
        self.score += score_rate * (self.raw_score - self.score)

        strength = float(
            np.clip(self.score / self.config.full_strength_score, 0.0, 1.0)
        )
        confidence_floor = 1.0 - strength * (1.0 - self.config.minimum_retention)
        maximum_candidate = min(1.0, self.retention + self.config.release_rate)
        minimum_candidate = max(
            self.config.minimum_retention,
            self.retention - self.config.attack_rate,
            min(confidence_floor, maximum_candidate),
        )
        best_retention = maximum_candidate
        if self.score > 1e-4 and len(self.output_history) >= 2:
            raw_velocity = raw_value - self.raw_history[-1]
            warp_value = np.array(
                [
                    warp_params[0],
                    warp_params[1],
                    warp_params[2] * 0.5 * self.diagonal,
                    warp_params[3] * 0.5 * self.diagonal,
                ],
                dtype=np.float64,
            )
            warp_scale = max(float(np.linalg.norm(warp_value)), 1e-6)
            best_cost = float("inf")
            for retention in np.linspace(
                minimum_candidate,
                maximum_candidate,
                self.config.grid_steps,
            ):
                candidate = self._candidate_pose(
                    raw_matrix,
                    warp_params,
                    float(retention),
                )
                acceleration_cost = self._acceleration(candidate, self.output_history)
                velocity_cost = float(
                    np.linalg.norm((candidate - self.output_history[-1]) - raw_velocity)
                )
                abstention_cost = (1.0 - float(retention)) * warp_scale
                cost = (
                    acceleration_cost
                    + intent * self.config.velocity_weight * velocity_cost
                    + (1.0 - intent)
                    * self.config.retention_weight
                    * abstention_cost
                )
                if cost < best_cost:
                    best_cost = cost
                    best_retention = float(retention)

        self.retention = float(best_retention)
        safe_warp = matrix_from_centered_params(
            warp_params * self.retention,
            self.frame_size,
        )
        emitted = self._candidate_pose(
            raw_matrix,
            warp_params,
            self.retention,
        )
        self.raw_history.append(raw_value)
        self.output_history.append(emitted)
        self.raw_history = self.raw_history[-2:]
        self.output_history = self.output_history[-2:]
        self.active = bool(self.retention < 0.999)
        return safe_warp

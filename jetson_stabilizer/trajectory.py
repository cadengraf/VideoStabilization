"""Causal camera-path composition and confidence-responsive smoothing."""

from __future__ import annotations

from math import pi
from typing import Tuple

import numpy as np

from .config import StabilizerConfig
from .geometry import (
    IDENTITY_3,
    as_homogeneous,
    centered_params,
    matrix_from_centered_params,
    unwrap_near,
)


class OneEuroTrajectory:
    """Filter a composed Sim(2) camera path without component-wise accumulation."""

    def __init__(self, config: StabilizerConfig, frame_size: Tuple[int, int]):
        self.config = config.smoothing
        self.frame_size = frame_size
        self.diagonal = max(float(np.hypot(*frame_size)), 1.0)
        self.reset()

    def reset(self) -> None:
        self.raw_path = IDENTITY_3.copy()
        self.filtered_pose = np.zeros(4, dtype=np.float64)
        self.previous_pose = np.zeros(4, dtype=np.float64)
        self.filtered_derivative = np.zeros(4, dtype=np.float64)
        self.rotation_intent = 0.0
        self.initialized = False

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray:
        cutoff_array = np.asarray(cutoff, dtype=np.float64)
        tau = 1.0 / (2.0 * pi * cutoff_array)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def update(
        self,
        step: np.ndarray,
        dt: float,
        confidence: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.raw_path = as_homogeneous(step) @ self.raw_path
        pose = centered_params(self.raw_path, self.frame_size)
        if self.initialized:
            pose[2] = unwrap_near(pose[2], self.previous_pose[2])

        if not self.initialized:
            self.filtered_pose = pose.copy()
            self.previous_pose = pose.copy()
            self.filtered_derivative.fill(0.0)
            self.initialized = True
        else:
            normalization = np.array(
                [self.diagonal, self.diagonal, pi, 0.10],
                dtype=np.float64,
            )
            derivative = (pose - self.previous_pose) / max(dt, 1e-4) / normalization
            derivative_alpha = self._alpha(self.config.derivative_cutoff_hz, dt)
            self.filtered_derivative = (
                derivative_alpha * derivative
                + (1.0 - derivative_alpha) * self.filtered_derivative
            )
            effective_confidence = max(
                self.config.confidence_floor,
                min(1.0, confidence),
            )
            cutoff = self.config.min_cutoff_hz + (
                self.config.responsiveness
                * np.abs(self.filtered_derivative)
                * effective_confidence
            )
            if self.config.rotation_intent_enabled:
                angular_rate_dps = abs(
                    np.degrees(self.filtered_derivative[2] * pi)
                )
                span = (
                    self.config.rotation_intent_full_dps
                    - self.config.rotation_intent_start_dps
                )
                rotation_target = float(
                    np.clip(
                        (angular_rate_dps - self.config.rotation_intent_start_dps)
                        / span,
                        0.0,
                        1.0,
                    )
                )
                translation_rate = float(np.linalg.norm(self.filtered_derivative[:2]))
                translation_span = (
                    self.config.rotation_intent_translation_full_per_s
                    - self.config.rotation_intent_translation_start_per_s
                )
                translation_target = float(
                    np.clip(
                        (
                            translation_rate
                            - self.config.rotation_intent_translation_start_per_s
                        )
                        / translation_span,
                        0.0,
                        1.0,
                    )
                )
                target_intent = max(rotation_target, translation_target)
                gate_cutoff = (
                    self.config.rotation_intent_cutoff_hz
                    if target_intent > self.rotation_intent
                    else self.config.derivative_cutoff_hz
                )
                gate_alpha = float(self._alpha(gate_cutoff, dt))
                self.rotation_intent += gate_alpha * (
                    target_intent - self.rotation_intent
                )
                intent_cutoff = self.config.min_cutoff_hz + self.rotation_intent * (
                    self.config.rotation_intent_cutoff_hz
                    - self.config.min_cutoff_hz
                )
                cutoff = np.maximum(cutoff, intent_cutoff)
            pose_alpha = self._alpha(cutoff, dt)
            self.filtered_pose = (
                pose_alpha * pose + (1.0 - pose_alpha) * self.filtered_pose
            )
            self.previous_pose = pose.copy()

        smooth_path = matrix_from_centered_params(self.filtered_pose, self.frame_size)
        correction = smooth_path @ np.linalg.inv(self.raw_path)
        correction = self._clamp_correction(correction)
        return correction, pose.copy(), self.filtered_pose.copy()

    def _clamp_correction(self, correction: np.ndarray) -> np.ndarray:
        params = centered_params(correction, self.frame_size)
        width, height = self.frame_size
        fraction = self.config.max_correction_fraction
        params[0] = np.clip(params[0], -width * fraction, width * fraction)
        params[1] = np.clip(params[1], -height * fraction, height * fraction)
        max_angle = np.radians(self.config.max_correction_degrees)
        params[2] = np.clip(params[2], -max_angle, max_angle)
        params[3] = np.clip(
            params[3],
            -self.config.max_correction_scale,
            self.config.max_correction_scale,
        )
        return matrix_from_centered_params(params, self.frame_size)

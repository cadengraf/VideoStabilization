"""Causal camera-path composition and confidence-responsive smoothing."""

from __future__ import annotations

from math import pi
from typing import Tuple

import numpy as np

from ..config import StabilizerConfig
from .quality_filter import AdaptiveKalmanPose, AlphaBetaPose, WindowIntent
from .transform_geometry import (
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
        self.intent_velocity = np.zeros(4, dtype=np.float64)
        self.intent_speed = np.zeros(4, dtype=np.float64)
        self.rotation_intent = 0.0
        self.initialized = False
        # Raw poses of the current path segment (window mode). A new list per
        # reset, so frames still waiting in a lookahead buffer keep theirs.
        self.segment: list = []
        self.window_intent = WindowIntent(self.config.intent_window_length)
        self.predictor = AlphaBetaPose(
            self.config.predictive_alpha,
            self.config.predictive_beta,
            self.config.predictive_intent_gain,
        )
        self.kalman = AdaptiveKalmanPose(
            np.array([
                self.config.kalman_translation_process_std,
                self.config.kalman_translation_process_std,
                self.config.kalman_rotation_process_std,
                self.config.kalman_scale_process_std,
            ]),
            np.array([
                self.config.kalman_translation_measurement_std,
                self.config.kalman_translation_measurement_std,
                self.config.kalman_rotation_measurement_std,
                self.config.kalman_scale_measurement_std,
            ]),
            self.config.kalman_turn_process_gain,
        )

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
            self.intent_velocity.fill(0.0)
            self.intent_speed.fill(0.0)
            self.initialized = True
            if self.config.predictive_enabled:
                self.predictor.update(pose, dt, confidence, np.zeros(4))
            if self.config.adaptive_kalman_enabled:
                self.kalman.update(self._normalize_pose(pose), dt, confidence, np.zeros(4))
        else:
            normalization = np.array(
                [self.diagonal, self.diagonal, pi, 0.10],
                dtype=np.float64,
            )
            derivative = (pose - self.previous_pose) / max(dt, 1e-4) / normalization
            window_intent = self.window_intent.update(derivative)
            derivative_alpha = self._alpha(self.config.derivative_cutoff_hz, dt)
            self.filtered_derivative = (
                derivative_alpha * derivative
                + (1.0 - derivative_alpha) * self.filtered_derivative
            )
            velocity_alpha = self._alpha(
                self.config.intent_velocity_cutoff_hz,
                dt,
            )
            speed_alpha = self._alpha(self.config.intent_speed_cutoff_hz, dt)
            self.intent_velocity = (
                velocity_alpha * derivative
                + (1.0 - velocity_alpha) * self.intent_velocity
            )
            self.intent_speed = (
                speed_alpha * np.abs(derivative)
                + (1.0 - speed_alpha) * self.intent_speed
            )
            if self.config.intent_coherence_enabled:
                axis_coherence = np.abs(self.intent_velocity) / np.maximum(
                    self.intent_speed,
                    1e-6,
                )
                coherence = np.clip(
                    (axis_coherence - self.config.intent_coherence_floor)
                    / max(1.0 - self.config.intent_coherence_floor, 1e-6),
                    0.0,
                    1.0,
                )
                coherence = self.config.intent_coherence_min_multiplier + (
                    1.0 - self.config.intent_coherence_min_multiplier
                ) * coherence
            else:
                coherence = np.ones(4, dtype=np.float64)
            if self.config.intent_window_enabled:
                coherence = self.config.intent_coherence_min_multiplier + (
                    1.0 - self.config.intent_coherence_min_multiplier
                ) * window_intent
            effective_confidence = max(
                self.config.confidence_floor,
                min(1.0, confidence),
            )
            base_cutoff = np.array([
                self.config.x_min_cutoff_hz
                or self.config.translation_min_cutoff_hz
                or self.config.min_cutoff_hz,
                self.config.y_min_cutoff_hz
                or self.config.translation_min_cutoff_hz
                or self.config.min_cutoff_hz,
                self.config.rotation_min_cutoff_hz or self.config.min_cutoff_hz,
                self.config.min_cutoff_hz,
            ])
            responsiveness = np.array([
                self.config.x_responsiveness
                or self.config.translation_responsiveness
                or self.config.responsiveness,
                self.config.y_responsiveness
                or self.config.translation_responsiveness
                or self.config.responsiveness,
                self.config.rotation_responsiveness or self.config.responsiveness,
                self.config.responsiveness,
            ])
            cutoff = base_cutoff + (
                responsiveness * np.abs(self.filtered_derivative)
                * coherence
                * effective_confidence
            )
            if self.config.rotation_intent_enabled:
                # Preserve legacy rate estimation; coherence only scales its response.
                intent_derivative = self.filtered_derivative
                angular_rate_dps = abs(
                    np.degrees(intent_derivative[2] * pi)
                )
                span = (
                    self.config.rotation_intent_full_dps
                    - self.config.rotation_intent_start_dps
                )
                rotation_magnitude = float(
                    np.clip(
                        (angular_rate_dps - self.config.rotation_intent_start_dps)
                        / span,
                        0.0,
                        1.0,
                    )
                )
                rotation_target = rotation_magnitude * float(coherence[2])
                translation_velocity = intent_derivative
                translation_rate = float(np.linalg.norm(translation_velocity[:2]))
                translation_span = (
                    self.config.rotation_intent_translation_full_per_s
                    - self.config.rotation_intent_translation_start_per_s
                )
                translation_magnitude = float(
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
                if self.config.intent_coherence_enabled:
                    translation_coherence = float(
                        np.linalg.norm(self.intent_velocity[:2])
                        / max(np.linalg.norm(self.intent_speed[:2]), 1e-6)
                    )
                    translation_coherence = float(
                        np.clip(
                            (
                                translation_coherence
                                - self.config.intent_coherence_floor
                            )
                            / max(1.0 - self.config.intent_coherence_floor, 1e-6),
                            0.0,
                            1.0,
                        )
                    )
                    translation_coherence = (
                        self.config.intent_coherence_min_multiplier
                        + (1.0 - self.config.intent_coherence_min_multiplier)
                        * translation_coherence
                    )
                else:
                    translation_coherence = 1.0
                translation_target = translation_magnitude * translation_coherence
                target_intent = max(rotation_target, translation_target)
                if self.config.intent_window_enabled:
                    target_intent = float(max(
                        window_intent[2] * min(1.0, abs(self.filtered_derivative[2]) * 30.0),
                        max(window_intent[0], window_intent[1])
                        * min(1.0, np.linalg.norm(self.filtered_derivative[:2])),
                    ))
                gate_cutoff = (
                    self.config.rotation_intent_cutoff_hz
                    if target_intent > self.rotation_intent
                    else self.config.derivative_cutoff_hz
                )
                gate_alpha = float(self._alpha(gate_cutoff, dt))
                self.rotation_intent += gate_alpha * (
                    target_intent - self.rotation_intent
                )
                intent_cutoff = base_cutoff + self.rotation_intent * np.maximum(
                    self.config.rotation_intent_cutoff_hz - base_cutoff, 0.0
                )
                cutoff = np.maximum(cutoff, intent_cutoff)
            pose_alpha = self._alpha(cutoff, dt)
            self.filtered_pose = (
                pose_alpha * pose + (1.0 - pose_alpha) * self.filtered_pose
            )
            if self.config.predictive_enabled:
                self.filtered_pose = self.predictor.update(
                    pose, dt, effective_confidence, window_intent
                )
            if self.config.adaptive_kalman_enabled:
                self.filtered_pose = self._denormalize_pose(self.kalman.update(
                    self._normalize_pose(pose), dt, confidence, window_intent,
                ))
            self.previous_pose = pose.copy()

        if self.config.mode == "window":
            self.segment.append(pose.copy())
            if self.config.window_lookahead_frames == 0:
                correction, smooth = self.window_correction(
                    self.segment, len(self.segment) - 1, dt
                )
                return correction, pose.copy(), smooth
        smooth_path = matrix_from_centered_params(self.filtered_pose, self.frame_size)
        correction = smooth_path @ np.linalg.inv(self.raw_path)
        correction = self._clamp_correction(correction)
        return correction, pose.copy(), self.filtered_pose.copy()

    def window_sigma(self, dt: float) -> float:
        """Window sigma in frames; narrowed by rotation intent if enabled."""
        sigma = float(self.config.window_sigma_frames)
        if not self.config.window_intent_adaptive or self.rotation_intent <= 0.0:
            return sigma
        # Gaussian -3 dB cutoff ~ 0.1325 / (sigma * dt); raise it towards
        # rotation_intent_cutoff_hz exactly as the one-euro intent path does.
        base = 0.1325 / (sigma * max(dt, 1e-4))
        cutoff = base + self.rotation_intent * max(
            self.config.rotation_intent_cutoff_hz - base, 0.0
        )
        return max(0.1325 / (cutoff * max(dt, 1e-4)), 0.25)

    def window_correction(
        self, segment: list, index: int, dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Gaussian-window correction for segment[index] using poses available now."""
        sigma = self.window_sigma(dt)
        lo = max(0, index - self.config.window_past_frames)
        hi = min(len(segment), index + self.config.window_lookahead_frames + 1)
        offsets = np.arange(lo, hi) - index
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        poses = np.asarray(segment[lo:hi])
        smooth = (weights[:, None] * poses).sum(0) / weights.sum()
        raw = matrix_from_centered_params(segment[index], self.frame_size)
        correction = matrix_from_centered_params(smooth, self.frame_size) @ np.linalg.inv(raw)
        return self._clamp_correction(correction), smooth

    def _normalize_pose(self, pose: np.ndarray) -> np.ndarray:
        return pose / np.array([self.diagonal, self.diagonal, pi, 0.10])

    def _denormalize_pose(self, pose: np.ndarray) -> np.ndarray:
        return pose * np.array([self.diagonal, self.diagonal, pi, 0.10])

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

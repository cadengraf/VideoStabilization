"""Frame-level orchestration of the stabilization methodology stages."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import StabilizerConfig
from .crop_constraint import AdaptiveCrop
from .transform_geometry import IDENTITY_3, centered_params, matrix_from_centered_params
from .feature_motion import GridMotionEstimator, MotionEstimate
from .risk_control import RiskAwareCorrection
from .causal_path import OneEuroTrajectory


@dataclass
class StabilizationResult:
    """Rendered frame plus motion, geometry, risk, and timing telemetry."""

    frame: np.ndarray
    correction: np.ndarray
    warp: np.ndarray
    motion: MotionEstimate
    raw_pose: np.ndarray
    smooth_pose: np.ndarray
    zoom: float
    valid_ratio: float
    motion_ms: float
    warp_ms: float
    rotation_intent: float
    correction_fraction: float
    risk_active: bool
    risk_score: float
    risk_retention: float
    risk_raw_acceleration_px: float
    risk_corrected_acceleration_px: float
    reset: bool = False


class CausalGlobalStabilizer:
    """Stateful causal engine that executes each methodology stage in order."""

    def __init__(self, config: StabilizerConfig):
        self.config = config
        self.estimator = GridMotionEstimator(config)
        self.previous_gray: Optional[np.ndarray] = None
        self.frame_size: Optional[Tuple[int, int]] = None
        self.trajectory: Optional[OneEuroTrajectory] = None
        self.crop: Optional[AdaptiveCrop] = None
        self.risk: Optional[RiskAwareCorrection] = None
        self.failures = 0
        self.predicted_step = np.zeros(4, dtype=np.float64)

    def reset(self, frame: Optional[np.ndarray] = None) -> None:
        """Reset every stateful stage, optionally initializing a new frame."""
        if hasattr(self.estimator, "reset_hybrid"):
            self.estimator.reset_hybrid()
        self.previous_gray = None
        self.failures = 0
        self.predicted_step.fill(0.0)
        if self.trajectory is not None:
            self.trajectory.reset()
        if self.crop is not None:
            self.crop.reset()
        if self.risk is not None:
            self.risk.reset()
        if frame is not None:
            self._initialize(frame)

    def _initialize(self, frame: np.ndarray) -> None:
        if self.previous_gray is not None and hasattr(self.estimator, "reset_hybrid"):
            self.estimator.reset_hybrid()
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        self.trajectory = OneEuroTrajectory(self.config, self.frame_size)
        self.crop = AdaptiveCrop(self.config, self.frame_size)
        self.risk = RiskAwareCorrection(self.config, self.frame_size)
        self.failures = 0
        self.predicted_step.fill(0.0)
        self.previous_gray, _ = self.estimator.prepare(frame)

    def process(
        self,
        frame: np.ndarray,
        dt: Optional[float] = None,
    ) -> StabilizationResult:
        """Estimate, plan, constrain, guard, and render one frame."""
        if dt is None or not np.isfinite(dt) or dt <= 0:
            dt = 1.0 / max(self.config.capture.fps, 1.0)
        height, width = frame.shape[:2]
        if self.frame_size != (width, height) or self.previous_gray is None:
            self._initialize(frame)
            return self._first_result(frame, reset=True)

        motion_start = perf_counter()
        current_gray, _ = self.estimator.prepare(frame)
        motion = self.estimator.estimate(
            self.previous_gray,
            current_gray,
            self.frame_size,
        )
        step, reset = self._select_path_step(motion)
        correction, raw_pose, smooth_pose = self.trajectory.update(
            step,
            dt,
            motion.confidence,
        )
        warp, zoom, correction, _ = self.crop.update(correction)
        warp = self.risk.update(
            warp,
            raw_pose,
            self.trajectory.rotation_intent,
            self.crop.correction_fraction,
        )
        if self.config.risk.enabled:
            zoom = float(np.exp(np.log(zoom) * self.risk.retention))
            correction = np.linalg.inv(self.crop._zoom_matrix(zoom)) @ warp
        valid_ratio = self.crop.valid_ratio(warp)
        motion_ms = (perf_counter() - motion_start) * 1000.0

        warp_start = perf_counter()
        stabilized = self._render(frame, warp, (width, height))
        warp_ms = (perf_counter() - warp_start) * 1000.0
        self.previous_gray = current_gray
        return StabilizationResult(
            frame=stabilized,
            correction=correction,
            warp=warp,
            motion=motion,
            raw_pose=raw_pose,
            smooth_pose=smooth_pose,
            zoom=zoom,
            valid_ratio=valid_ratio,
            motion_ms=motion_ms,
            warp_ms=warp_ms,
            rotation_intent=self.trajectory.rotation_intent,
            correction_fraction=self.crop.correction_fraction,
            risk_active=self.risk.active,
            risk_score=self.risk.score,
            risk_retention=self.risk.retention,
            risk_raw_acceleration_px=self.risk.raw_acceleration_px,
            risk_corrected_acceleration_px=self.risk.corrected_acceleration_px,
            reset=reset,
        )

    def _select_path_step(self, motion: MotionEstimate) -> tuple[np.ndarray, bool]:
        """Choose accepted, predicted, or reset motion for trajectory composition."""
        if motion.scene_cut:
            self._reset_path_state()
            return IDENTITY_3, True
        if motion.accepted:
            self.failures = 0
            self.predicted_step = centered_params(motion.matrix, self.frame_size)
            return motion.matrix, False

        self.failures += 1
        self.predicted_step *= self.config.smoothing.prediction_decay
        if self.failures >= self.config.smoothing.reset_after_failures:
            self._reset_path_state()
            return IDENTITY_3, True
        return matrix_from_centered_params(
            self.predicted_step,
            self.frame_size,
        ), False

    def _reset_path_state(self) -> None:
        self.trajectory.reset()
        self.crop.reset()
        self.risk.reset()
        self.failures = 0
        self.predicted_step.fill(0.0)

    def _render(
        self,
        frame: np.ndarray,
        warp: np.ndarray,
        size: Tuple[int, int],
    ) -> np.ndarray:
        return cv2.warpAffine(
            frame,
            warp[:2].astype(np.float32),
            size,
            flags=self._interpolation(),
            borderMode=self._border_mode(),
            borderValue=(0, 0, 0),
        )

    def _first_result(self, frame: np.ndarray, reset: bool) -> StabilizationResult:
        warp, zoom, correction, valid_ratio = self.crop.update(IDENTITY_3)
        height, width = frame.shape[:2]
        stabilized = self._render(frame, warp, (width, height))
        return StabilizationResult(
            frame=stabilized,
            correction=correction,
            warp=warp,
            motion=MotionEstimate.identity("initial"),
            raw_pose=np.zeros(4, dtype=np.float64),
            smooth_pose=np.zeros(4, dtype=np.float64),
            zoom=zoom,
            valid_ratio=valid_ratio,
            motion_ms=0.0,
            warp_ms=0.0,
            rotation_intent=0.0,
            correction_fraction=self.crop.correction_fraction,
            risk_active=False,
            risk_score=0.0,
            risk_retention=1.0,
            risk_raw_acceleration_px=0.0,
            risk_corrected_acceleration_px=0.0,
            reset=reset,
        )

    def _interpolation(self) -> int:
        if self.config.runtime.interpolation == "lanczos":
            return cv2.INTER_LANCZOS4
        return cv2.INTER_LINEAR

    def _border_mode(self) -> int:
        return {
            "reflect": cv2.BORDER_REFLECT_101,
            "replicate": cv2.BORDER_REPLICATE,
            "constant": cv2.BORDER_CONSTANT,
        }[self.config.crop.border_mode]


# Keep the original import for applications that used the lower-level engine.
VideoStabilizer = CausalGlobalStabilizer

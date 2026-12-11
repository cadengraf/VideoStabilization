"""Frame-level orchestration of the stabilization methodology stages."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from copy import deepcopy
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
from .quality_fill import TemporalBorderFiller
from .quality_resolution import grayscale_at, needs_high_resolution
from .turn_gate import SelectiveCorrectionGate

# Methods the foreground guard uses for a rejected (untrusted) step.
GUARD_REJECTIONS = frozenset(
    {"foreground-ambiguous", "foreground-static-background", "foreground-rejected"}
)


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
    uniform_fraction: float
    rotation_fraction: float
    translation_fraction: float
    risk_active: bool
    risk_score: float
    risk_retention: float
    risk_raw_acceleration_px: float
    risk_corrected_acceleration_px: float
    resize_ms: float = 0.0
    filter_ms: float = 0.0
    crop_ms: float = 0.0
    risk_ms: float = 0.0
    reset: bool = False
    fill_ratio: float = 0.0
    high_resolution_retry: bool = False
    turn_speed_dps: float = 0.0
    turn_score: float = 0.0
    crop_pressure: float = 0.0
    gate_retention: float = 1.0


class CausalGlobalStabilizer:
    """Stateful causal engine that executes each methodology stage in order."""

    def __init__(self, config: StabilizerConfig):
        self.config = config
        self.estimator = GridMotionEstimator(config)
        self.previous_gray: Optional[np.ndarray] = None
        self.previous_frame: Optional[np.ndarray] = None
        self.filler = TemporalBorderFiller()
        self.frame_size: Optional[Tuple[int, int]] = None
        self.trajectory: Optional[OneEuroTrajectory] = None
        self.crop: Optional[AdaptiveCrop] = None
        self.risk: Optional[RiskAwareCorrection] = None
        self.turn_gate: Optional[SelectiveCorrectionGate] = None
        self.failures = 0
        self.predicted_step = np.zeros(4, dtype=np.float64)
        self._pending: deque = deque()
        cuda_available = (
            hasattr(cv2, "cuda")
            and hasattr(cv2.cuda, "warpAffine")
            and cv2.cuda.getCudaEnabledDeviceCount() > 0
            and config.runtime.interpolation == "linear"
        )
        if config.runtime.warp_backend == "cuda" and not cuda_available:
            raise RuntimeError("CUDA warp requested but OpenCV CUDA warpAffine is unavailable")
        self.warp_backend = (
            "cuda"
            if cuda_available and config.runtime.warp_backend in {"cuda", "auto"}
            else "cpu"
        )

    def reset(self, frame: Optional[np.ndarray] = None) -> None:
        """Reset every stateful stage, optionally initializing a new frame."""
        if hasattr(self.estimator, "reset_hybrid"):
            self.estimator.reset_hybrid()
        self.estimator.reset()
        self.previous_gray = None
        self.previous_frame = None
        self.filler.reset()
        self.failures = 0
        self.predicted_step.fill(0.0)
        self._pending.clear()
        if self.trajectory is not None:
            self.trajectory.reset()
        if self.crop is not None:
            self.crop.reset()
        if self.risk is not None:
            self.risk.reset()
        if self.turn_gate is not None:
            self.turn_gate.reset()
        if frame is not None:
            self._initialize(frame)

    def _initialize(self, frame: np.ndarray) -> None:
        if self.previous_gray is not None and hasattr(self.estimator, "reset_hybrid"):
            self.estimator.reset_hybrid()
        self.estimator.reset()
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        self.trajectory = OneEuroTrajectory(self.config, self.frame_size)
        self.crop = AdaptiveCrop(self.config, self.frame_size)
        self.risk = RiskAwareCorrection(self.config, self.frame_size)
        self.turn_gate = SelectiveCorrectionGate(self.config.turn_gate, self.frame_size)
        self.failures = 0
        self.predicted_step.fill(0.0)
        self._pending.clear()
        self.previous_gray, _ = self.estimator.prepare(frame)
        self.previous_frame = frame.copy() if self.config.motion.adaptive_resolution else None
        self.filler.reset()

    def process(
        self,
        frame: np.ndarray,
        dt: Optional[float] = None,
    ) -> Optional[StabilizationResult]:
        """Estimate, plan, constrain, guard, and render one frame.

        Returns None while a window lookahead buffer fills; call flush() at the
        end of the stream for the remaining frames.
        """
        if dt is None or not np.isfinite(dt) or dt <= 0:
            dt = 1.0 / max(self.config.capture.fps, 1.0)
        height, width = frame.shape[:2]
        if self.frame_size != (width, height) or self.previous_gray is None:
            self._initialize(frame)
            return self._first_result(frame, reset=True)

        motion_start = perf_counter()
        current_gray, _ = self.estimator.prepare(frame)
        resize_ms = (perf_counter() - motion_start) * 1000.0
        motion = self.estimator.estimate(
            self.previous_gray,
            current_gray,
            self.frame_size,
        )
        high_retry = False
        cfg = self.config.motion
        if (
            cfg.adaptive_resolution
            and self.previous_frame is not None
            and not self.config.hybrid.enabled
            and needs_high_resolution(
                motion,
                minimum_confidence=cfg.retry_below_confidence,
                minimum_inliers=cfg.retry_below_inliers,
            )
        ):
            high_retry = True
            high_config = deepcopy(self.config)
            high_config.motion.estimate_width = cfg.hard_estimate_width
            high_config.motion.estimate_height = cfg.hard_estimate_height
            high_config.motion.adaptive_resolution = False
            high_estimator = type(self.estimator)(high_config)
            previous_high = grayscale_at(
                self.previous_frame, cfg.hard_estimate_width, cfg.hard_estimate_height
            )
            current_high = grayscale_at(
                frame, cfg.hard_estimate_width, cfg.hard_estimate_height
            )
            high_motion = high_estimator.estimate(previous_high, current_high, self.frame_size)
            if high_motion.accepted and (
                not motion.accepted or high_motion.confidence > motion.confidence
            ):
                high_motion.method = f"high-res-{high_motion.method}"
                motion = high_motion
                self.estimator._prior_matrix = motion.matrix.copy()
                self.estimator._prior_frame_size = self.frame_size
        filter_start = perf_counter()
        step, reset = self._select_path_step(motion)
        correction, raw_pose, smooth_pose = self.trajectory.update(
            step,
            dt,
            motion.confidence,
        )
        self.previous_gray = current_gray
        self.previous_frame = frame.copy() if cfg.adaptive_resolution else None
        timing = (motion_start, filter_start, resize_ms, high_retry)
        lookahead = self._lookahead()
        if lookahead == 0:
            return self._finish(
                frame, step, dt, motion, reset, correction, raw_pose, smooth_pose, timing
            )
        self._pending.append((
            frame, step, dt, motion, reset,
            self.trajectory.segment, len(self.trajectory.segment) - 1, timing,
        ))
        if len(self._pending) <= lookahead:
            return None
        return self._emit_pending()

    def _lookahead(self) -> int:
        smoothing = self.config.smoothing
        return smoothing.window_lookahead_frames if smoothing.mode == "window" else 0

    def _emit_pending(self) -> StabilizationResult:
        frame, step, dt, motion, reset, segment, index, timing = self._pending.popleft()
        correction, smooth_pose = self.trajectory.window_correction(segment, index, dt)
        return self._finish(
            frame, step, dt, motion, reset, correction,
            np.asarray(segment[index], dtype=np.float64).copy(), smooth_pose, timing,
        )

    def flush(self) -> list:
        """Emit frames still held by a window lookahead (end of stream)."""
        results = []
        while self._pending:
            results.append(self._emit_pending())
        return results

    def _finish(
        self, frame, step, dt, motion, reset, correction, raw_pose, smooth_pose, timing,
    ) -> StabilizationResult:
        """Gate, crop, guard, and render one frame from its path correction."""
        motion_start, filter_start, resize_ms, high_retry = timing
        height, width = frame.shape[:2]
        correction = self.turn_gate.update(
            correction,
            step,
            dt,
            motion.accepted and not reset,
            self.crop.correction_fraction,
        )
        filter_ms = (perf_counter() - filter_start) * 1000.0
        crop_start = perf_counter()
        warp, zoom, correction, _ = self.crop.update(correction)
        crop_ms = (perf_counter() - crop_start) * 1000.0
        risk_start = perf_counter()
        warp = self.risk.update(
            warp,
            raw_pose,
            self.trajectory.rotation_intent,
            self.crop.correction_fraction,
        )
        if self.config.risk.enabled:
            zoom = float(np.exp(np.log(zoom) * self.risk.retention))
            correction = np.linalg.inv(self.crop._zoom_matrix(zoom)) @ warp
        risk_ms = (perf_counter() - risk_start) * 1000.0
        geometry_start = perf_counter()
        valid_ratio = self.crop.valid_ratio(warp)
        crop_ms += (perf_counter() - geometry_start) * 1000.0
        motion_ms = (perf_counter() - motion_start) * 1000.0

        warp_start = perf_counter()
        stabilized = self._render(frame, warp, (width, height))
        fill_ratio = 0.0
        if self.config.crop.temporal_fill and self.config.crop.temporal_fill_render:
            if reset:
                self.filler.reset()
            stabilized, fill_ratio = self.filler.fill(
                stabilized, (height, width), warp, step,
                feather_pixels=self.config.crop.temporal_fill_feather_pixels,
            )
        warp_ms = (perf_counter() - warp_start) * 1000.0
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
            resize_ms=resize_ms,
            filter_ms=filter_ms,
            crop_ms=crop_ms,
            risk_ms=risk_ms,
            rotation_intent=self.trajectory.rotation_intent,
            correction_fraction=self.crop.correction_fraction,
            uniform_fraction=self.crop.uniform_fraction,
            rotation_fraction=self.crop.rotation_fraction,
            translation_fraction=self.crop.translation_fraction,
            risk_active=self.risk.active,
            risk_score=self.risk.score,
            risk_retention=self.risk.retention,
            risk_raw_acceleration_px=self.risk.raw_acceleration_px,
            risk_corrected_acceleration_px=self.risk.corrected_acceleration_px,
            reset=reset,
            fill_ratio=fill_ratio,
            high_resolution_retry=high_retry,
            turn_speed_dps=self.turn_gate.turn_speed_dps,
            turn_score=self.turn_gate.turn_score,
            crop_pressure=self.turn_gate.crop_pressure,
            gate_retention=self.turn_gate.retention,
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

        guard = self.config.foreground
        guard_rejection = motion.method in GUARD_REJECTIONS
        if (guard_rejection and guard.rejection_mode == "hold") or (
            motion.method == "foreground-ambiguous"
            and guard.hold_ambiguous_motion
        ):
            # An ambiguous foreground vote is neither a scene cut nor a trusted
            # motion step. Preserve the path, but never extrapolate the rejected
            # estimate or reuse its LK prior on the next frame.
            self.failures = 0
            self.predicted_step.fill(0.0)
            self.estimator.reset()
            return IDENTITY_3, False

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
        self.turn_gate.reset()
        self.failures = 0
        self.predicted_step.fill(0.0)
        self.estimator.reset()
        self.filler.reset()

    def _render(
        self,
        frame: np.ndarray,
        warp: np.ndarray,
        size: Tuple[int, int],
    ) -> np.ndarray:
        if self.warp_backend == "cuda":
            try:
                source = cv2.cuda_GpuMat()
                source.upload(frame)
                warped = cv2.cuda.warpAffine(
                    source,
                    warp[:2].astype(np.float32),
                    size,
                    flags=self._interpolation(),
                    borderMode=self._border_mode(),
                    borderValue=(0, 0, 0),
                )
                return warped.download()
            except cv2.error as error:
                if self.config.runtime.warp_backend == "cuda":
                    raise RuntimeError("CUDA warp failed") from error
                self.warp_backend = "cpu"
                print(f"CUDA warp unavailable for this stream; using CPU: {error}")
        return cv2.warpAffine(
            frame,
            warp[:2].astype(np.float32),
            size,
            flags=self._interpolation(),
            borderMode=self._border_mode(),
            borderValue=(0, 0, 0),
        )

    def _first_result(self, frame: np.ndarray, reset: bool) -> StabilizationResult:
        crop_start = perf_counter()
        warp, zoom, correction, valid_ratio = self.crop.update(IDENTITY_3)
        crop_ms = (perf_counter() - crop_start) * 1000.0
        height, width = frame.shape[:2]
        warp_start = perf_counter()
        stabilized = self._render(frame, warp, (width, height))
        if self.config.crop.temporal_fill and self.config.crop.temporal_fill_render:
            stabilized, _ = self.filler.fill(
                stabilized, (height, width), warp, IDENTITY_3,
                feather_pixels=self.config.crop.temporal_fill_feather_pixels,
            )
        warp_ms = (perf_counter() - warp_start) * 1000.0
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
            warp_ms=warp_ms,
            crop_ms=crop_ms,
            rotation_intent=0.0,
            correction_fraction=self.crop.correction_fraction,
            uniform_fraction=self.crop.uniform_fraction,
            rotation_fraction=self.crop.rotation_fraction,
            translation_fraction=self.crop.translation_fraction,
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

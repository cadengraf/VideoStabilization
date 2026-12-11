"""Assembly of causal global similarity stabilization stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..config import ForegroundConfig, StabilizerConfig
from .crop_constraint import AdaptiveCrop
from .frame_engine import CausalGlobalStabilizer, StabilizationResult
from .foreground_guard import ForegroundGuardedEstimator
from .hybrid_features import HybridForegroundMotionEstimator, HybridGridMotionEstimator
from .feature_motion import GridMotionEstimator
from .risk_control import RiskAwareCorrection
from .causal_path import OneEuroTrajectory


@dataclass(frozen=True)
class PipelineComponents:
    """The concrete component responsible for each methodology stage."""

    motion_estimator: GridMotionEstimator
    trajectory_filter: Optional[OneEuroTrajectory]
    crop_projector: Optional[AdaptiveCrop]
    correction_guard: Optional[RiskAwareCorrection]


class StabilizationPipeline:
    """Compose causal global similarity stabilization for one video stream.

    A frame follows this sequence:

    1. ``motion_estimator`` tracks distributed features and estimates Sim(2).
    2. ``trajectory_filter`` composes and causally smooths the camera path.
    3. ``crop_projector`` limits correction to source-valid output geometry.
    4. ``correction_guard`` attenuates a harmful complete global correction.
    5. The engine renders the selected affine warp and emits telemetry.

    Live/API use enables :class:`ForegroundGuardedEstimator`. With hybrid mode
    disabled, passing ``foreground_guard=False`` selects the frozen paper
    estimator. Hybrid mode replaces only that estimator's correspondence source.
    """

    def __init__(
        self,
        config: StabilizerConfig,
        *,
        foreground_guard: Optional[bool] = None,
        foreground_config: Optional[ForegroundConfig] = None,
    ) -> None:
        self.config = config
        self.foreground_guard = (
            config.foreground.enabled
            if foreground_guard is None
            else bool(foreground_guard)
        )
        self._engine = CausalGlobalStabilizer(config)
        if config.hybrid.enabled and self.foreground_guard:
            self._engine.estimator = HybridForegroundMotionEstimator(
                config,
                foreground_config,
            )
        elif config.hybrid.enabled:
            self._engine.estimator = HybridGridMotionEstimator(config)
        elif self.foreground_guard:
            self._engine.estimator = ForegroundGuardedEstimator(
                config,
                foreground_config,
            )

    @property
    def components(self) -> PipelineComponents:
        """Return the current stage objects for inspection and instrumentation."""
        return PipelineComponents(
            motion_estimator=self._engine.estimator,
            trajectory_filter=self._engine.trajectory,
            crop_projector=self._engine.crop,
            correction_guard=self._engine.risk,
        )

    @property
    def warp_backend(self) -> str:
        """Backend selected for rendering after checking OpenCV capabilities."""
        return self._engine.warp_backend

    def reset(self) -> None:
        """Reset every stateful stage at a stream boundary."""
        self._engine.reset()

    def process(
        self,
        frame: np.ndarray,
        dt: Optional[float] = None,
    ) -> Optional[StabilizationResult]:
        """Process one frame through every stage in causal order.

        None while a smoothing lookahead buffer fills (smoothing.mode=window,
        window_lookahead_frames > 0); flush() returns the held frames.
        """
        return self._engine.process(frame, dt)

    def flush(self) -> list:
        """Return frames still held by a lookahead buffer, in order."""
        return self._engine.flush()

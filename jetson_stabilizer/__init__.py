"""JetsonStab: causal global similarity stabilization for NVIDIA Jetson."""

from .api import (
    StabilizedCapture,
    Stabilizer,
    VideoSummary,
    create_config,
    load_profile,
    open_webcam,
    preview_webcam,
    stabilize_video,
)
from .config import ForegroundConfig, HybridConfig, StabilizerConfig, load_config
from .causal_global_stabilization.frame_engine import CausalGlobalStabilizer, StabilizationResult, VideoStabilizer
from .causal_global_stabilization.foreground_guard import ForegroundGuardConfig, ForegroundGuardedEstimator
from .causal_global_stabilization.hybrid_features import HybridForegroundMotionEstimator, HybridGridMotionEstimator
from .causal_global_stabilization.pipeline import PipelineComponents, StabilizationPipeline

__all__ = [
    "StabilizedCapture",
    "Stabilizer",
    "StabilizerConfig",
    "StabilizationResult",
    "ForegroundGuardConfig",
    "ForegroundGuardedEstimator",
    "ForegroundConfig",
    "HybridConfig",
    "HybridForegroundMotionEstimator",
    "HybridGridMotionEstimator",
    "PipelineComponents",
    "StabilizationPipeline",
    "VideoSummary",
    "CausalGlobalStabilizer",
    "VideoStabilizer",
    "create_config",
    "load_config",
    "load_profile",
    "open_webcam",
    "preview_webcam",
    "stabilize_video",
]

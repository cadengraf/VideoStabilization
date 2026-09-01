"""Compatibility facade for the split stabilization methodology.

New code should import a stage from ``geometry``, ``motion``, ``trajectory``,
``crop``, ``risk``, or ``engine``. Existing integrations may keep importing the
same names from ``core``.
"""

from .crop import AdaptiveCrop
from .engine import StabilizationResult, VideoStabilizer
from .geometry import (
    IDENTITY_3,
    as_homogeneous,
    centered_params,
    matrix_from_centered_params,
    unwrap_near,
)
from .motion import GridMotionEstimator, MotionEstimate
from .risk import RiskAwareCorrection
from .trajectory import OneEuroTrajectory

__all__ = [
    "AdaptiveCrop",
    "GridMotionEstimator",
    "IDENTITY_3",
    "MotionEstimate",
    "OneEuroTrajectory",
    "RiskAwareCorrection",
    "StabilizationResult",
    "VideoStabilizer",
    "as_homogeneous",
    "centered_params",
    "matrix_from_centered_params",
    "unwrap_near",
]

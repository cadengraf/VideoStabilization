"""Decision and frame preparation for optional hard-frame motion retries."""

from __future__ import annotations

import cv2
import numpy as np

from .feature_motion import MotionEstimate


def needs_high_resolution(
    estimate: MotionEstimate,
    *,
    minimum_confidence: float,
    minimum_inliers: int,
) -> bool:
    if estimate.scene_cut and estimate.method == "scene-cut":
        return False
    return bool(
        not estimate.accepted
        or estimate.confidence < minimum_confidence
        or estimate.inliers < minimum_inliers
    )


def grayscale_at(
    frame: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    original_height, original_width = frame.shape[:2]
    scale = min(width / max(original_width, 1), height / max(original_height, 1), 1.0)
    size = (max(2, round(original_width * scale)), max(2, round(original_height * scale)))
    small = frame if size == (original_width, original_height) else cv2.resize(
        frame, size, interpolation=cv2.INTER_AREA
    )
    return small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

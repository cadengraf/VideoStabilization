"""Similarity-transform geometry shared by every stabilization stage."""

from __future__ import annotations

from math import exp, log, pi
from typing import Tuple

import numpy as np


IDENTITY_3 = np.eye(3, dtype=np.float64)


def as_homogeneous(matrix: np.ndarray) -> np.ndarray:
    """Convert an affine matrix to a 3x3 homogeneous transform."""
    result = IDENTITY_3.copy()
    result[:2, :] = np.asarray(matrix, dtype=np.float64)[:2, :]
    return result


def centered_params(matrix: np.ndarray, frame_size: Tuple[int, int]) -> np.ndarray:
    """Return center displacement, angle, and log-scale for a similarity matrix."""
    width, height = frame_size
    transform = as_homogeneous(matrix)
    linear = transform[:2, :2]
    scale = max(1e-8, float(np.hypot(linear[0, 0], linear[1, 0])))
    angle = float(np.arctan2(linear[1, 0], linear[0, 0]))
    center = np.array([width * 0.5, height * 0.5], dtype=np.float64)
    displacement = linear @ center + transform[:2, 2] - center
    return np.array(
        [displacement[0], displacement[1], angle, log(scale)],
        dtype=np.float64,
    )


def matrix_from_centered_params(
    params: np.ndarray,
    frame_size: Tuple[int, int],
) -> np.ndarray:
    """Construct a source-to-destination similarity transform around frame center."""
    width, height = frame_size
    dx, dy, angle, log_scale = np.asarray(params, dtype=np.float64)
    scale = exp(float(log_scale))
    cosine = np.cos(angle) * scale
    sine = np.sin(angle) * scale
    linear = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    center = np.array([width * 0.5, height * 0.5], dtype=np.float64)
    translation = center + np.array([dx, dy]) - linear @ center
    result = IDENTITY_3.copy()
    result[:2, :2] = linear
    result[:2, 2] = translation
    return result


def unwrap_near(value: float, reference: float) -> float:
    """Choose the equivalent angle closest to a prior unwrapped angle."""
    return reference + ((value - reference + pi) % (2.0 * pi) - pi)

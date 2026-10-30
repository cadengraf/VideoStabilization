"""Optional spatially balanced similarity fitting for difficult motion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BalancedFit:
    matrix: np.ndarray
    inliers: np.ndarray


def _similarity_from_pair(source: np.ndarray, destination: np.ndarray) -> np.ndarray | None:
    baseline = source[1] - source[0]
    measured = destination[1] - destination[0]
    denominator = float(baseline @ baseline)
    if denominator < 16.0:
        return None
    a = float(measured @ baseline) / denominator
    b = float(measured[1] * baseline[0] - measured[0] * baseline[1]) / denominator
    linear = np.array([[a, -b], [b, a]], dtype=np.float64)
    translation = destination[0] - linear @ source[0]
    return np.column_stack((linear, translation))


def _weighted_refine(
    source: np.ndarray,
    destination: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray | None:
    total = float(weights.sum())
    if total <= 0.0 or len(source) < 2:
        return None
    source_mean = (weights[:, None] * source).sum(axis=0) / total
    destination_mean = (weights[:, None] * destination).sum(axis=0) / total
    centered_source = source - source_mean
    centered_destination = destination - destination_mean
    denominator = float(np.sum(weights * np.sum(centered_source**2, axis=1)))
    if denominator < 16.0:
        return None
    a = float(np.sum(weights * np.sum(centered_source * centered_destination, axis=1))) / denominator
    b = float(np.sum(weights * (
        centered_source[:, 0] * centered_destination[:, 1]
        - centered_source[:, 1] * centered_destination[:, 0]
    ))) / denominator
    linear = np.array([[a, -b], [b, a]], dtype=np.float64)
    translation = destination_mean - linear @ source_mean
    return np.column_stack((linear, translation))


def _residuals(matrix: np.ndarray, source: np.ndarray, destination: np.ndarray) -> np.ndarray:
    predicted = source @ matrix[:, :2].T + matrix[:, 2]
    return np.linalg.norm(predicted - destination, axis=1)


def _cell_weights(
    points: np.ndarray,
    shape: tuple[int, int],
    rows: int,
    columns: int,
) -> np.ndarray:
    height, width = shape
    column = np.clip((points[:, 0] * columns / max(width, 1)).astype(int), 0, columns - 1)
    row = np.clip((points[:, 1] * rows / max(height, 1)).astype(int), 0, rows - 1)
    cells = row * columns + column
    counts = np.bincount(cells, minlength=rows * columns)
    return 1.0 / np.maximum(counts[cells], 1)


def fit_balanced_similarity(
    source: np.ndarray,
    destination: np.ndarray,
    shape: tuple[int, int],
    *,
    rows: int,
    columns: int,
    threshold: float,
    iterations: int,
    confidence: np.ndarray | None = None,
    prior: np.ndarray | None = None,
    prior_weight: float = 0.02,
    seed: int = 0,
) -> BalancedFit | None:
    """Fit a similarity using weighted two-point hypotheses and all-point scoring.

    Spatial weights give each occupied grid cell equal total influence. Track
    confidence changes both sampling probability and consensus score. A weak
    prior penalty resolves near-ties without overriding a clear new consensus.
    """
    count = len(source)
    if count < 2 or len(destination) != count:
        return None
    weights = _cell_weights(source, shape, rows, columns)
    if confidence is not None:
        weights *= np.clip(np.asarray(confidence, dtype=np.float64), 0.05, 1.0)
    weights /= max(float(weights.sum()), 1e-12)
    prior_xy = None
    if prior is not None:
        center = np.array([shape[1] / 2.0, shape[0] / 2.0])
        prior_xy = prior[:, :2] @ center + prior[:, 2]
    rng = np.random.default_rng(seed)
    best_matrix = None
    best_inliers = None
    best_score = -np.inf
    for _ in range(iterations):
        choice = rng.choice(count, size=2, replace=False, p=weights)
        matrix = _similarity_from_pair(source[choice], destination[choice])
        if matrix is None:
            continue
        residuals = _residuals(matrix, source, destination)
        inliers = residuals <= threshold
        if np.count_nonzero(inliers) < 2:
            continue
        score = float(weights[inliers].sum())
        if prior_xy is not None:
            center_xy = matrix[:, :2] @ center + matrix[:, 2]
            score -= prior_weight * min(
                float(np.linalg.norm(center_xy - prior_xy)) / max(threshold, 1e-6),
                3.0,
            )
        if score > best_score:
            best_score = score
            best_matrix = matrix
            best_inliers = inliers
        if best_score > 0.95:
            break
    if best_matrix is None or best_inliers is None:
        return None
    matrix = best_matrix
    inliers = best_inliers
    for _ in range(2):
        refined = _weighted_refine(source[inliers], destination[inliers], weights[inliers])
        if refined is None:
            break
        matrix = refined
        inliers = _residuals(matrix, source, destination) <= threshold
        if np.count_nonzero(inliers) < 2:
            return None
    return BalancedFit(matrix.astype(np.float64), inliers.astype(np.uint8).reshape(-1, 1))

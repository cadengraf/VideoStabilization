#!/usr/bin/env python3
"""Independent, output-based metrics for video stabilization papers.

This evaluator deliberately does not import the stabilizer or consume its logged
motion.  It reopens the input and rendered output, estimates homographies with
ORB correspondences, and implements the commonly reported FOV, distortion, and
frequency-domain stability metrics.  It also reports estimator coverage and a
tile-correlation artifact diagnostic so failed registrations cannot disappear
inside an average.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


RESULT_FIELDS = [
    "id",
    "split",
    "category",
    "method",
    "input",
    "output",
    "reference",
    "status",
    "error",
    "frames",
    "fps",
    "temporal_registration_fraction_input",
    "temporal_registration_fraction_output",
    "spatial_registration_fraction",
    "stability_score",
    "paper_style_stability_score",
    "input_stability_score",
    "reference_stability_score",
    "independent_hf_reduction_percent",
    "input_hf_rms",
    "output_hf_rms",
    "fov_normalized_output_hf_rms",
    "fov_normalized_hf_reduction_percent",
    "translation_hf_reduction_percent",
    "rotation_hf_reduction_percent",
    "input_motion_shock_p95_px",
    "output_motion_shock_p95_px",
    "fov_normalized_output_motion_shock_p95_px",
    "motion_shock_reduction_percent",
    "fov_normalized_motion_shock_reduction_percent",
    "fov_ratio_mean",
    "fov_ratio_p05",
    "valid_output_coverage_mean",
    "valid_output_coverage_p05",
    "retained_source_area_mean",
    "retained_source_area_p05",
    "distortion_score_min",
    "distortion_score_p05",
    "tile_correlation_mean",
]

SUMMARY_METRICS = [
    "temporal_registration_fraction_input",
    "temporal_registration_fraction_output",
    "spatial_registration_fraction",
    "stability_score",
    "paper_style_stability_score",
    "input_stability_score",
    "reference_stability_score",
    "independent_hf_reduction_percent",
    "input_hf_rms",
    "output_hf_rms",
    "fov_normalized_output_hf_rms",
    "fov_normalized_hf_reduction_percent",
    "translation_hf_reduction_percent",
    "rotation_hf_reduction_percent",
    "input_motion_shock_p95_px",
    "output_motion_shock_p95_px",
    "fov_normalized_output_motion_shock_p95_px",
    "motion_shock_reduction_percent",
    "fov_normalized_motion_shock_reduction_percent",
    "fov_ratio_mean",
    "fov_ratio_p05",
    "valid_output_coverage_mean",
    "valid_output_coverage_p05",
    "retained_source_area_mean",
    "retained_source_area_p05",
    "distortion_score_min",
    "distortion_score_p05",
    "tile_correlation_mean",
]


@dataclass
class Registration:
    homography: np.ndarray
    matches: int
    inliers: int
    inlier_ratio: float


@dataclass
class EvaluatorConfig:
    estimate_width: int = 640
    orb_features: int = 1600
    ratio_test: float = 0.78
    ransac_threshold: float = 2.5
    min_matches: int = 24
    min_inliers: int = 16
    min_inlier_ratio: float = 0.35
    spatial_stride: int = 1
    tile_inner_crop: float = 0.10
    tile_rows: int = 6
    tile_cols: int = 6


class IndependentHomographyEstimator:
    """ORB-based evaluator kept separate from the KLT/Sim(2) method."""

    def __init__(self, config: EvaluatorConfig):
        self.config = config
        self.orb = cv2.ORB_create(
            nfeatures=config.orb_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            fastThreshold=10,
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def _prepare(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = frame.shape[:2]
        scale = min(1.0, self.config.estimate_width / max(width, 1))
        size = (max(8, round(width * scale)), max(8, round(height * scale)))
        small = frame if size == (width, height) else cv2.resize(
            frame, size, interpolation=cv2.INTER_AREA
        )
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        to_small = np.diag([scale, scale, 1.0]).astype(np.float64)
        return gray, to_small

    def describe(self, frame: np.ndarray):
        gray, scale = self._prepare(frame)
        points, descriptors = self.orb.detectAndCompute(gray, None)
        return points, descriptors, scale

    def estimate(self, source: np.ndarray, destination: np.ndarray) -> Optional[Registration]:
        return self.match(self.describe(source), self.describe(destination))

    def match(self, source, destination) -> Optional[Registration]:
        source_points, source_desc, source_scale = source
        destination_points, destination_desc, destination_scale = destination
        if source_desc is None or destination_desc is None:
            return None
        pairs = self.matcher.knnMatch(source_desc, destination_desc, k=2)
        good = [
            first
            for pair in pairs
            if len(pair) == 2
            for first, second in [pair]
            if first.distance < self.config.ratio_test * second.distance
        ]
        if len(good) < self.config.min_matches:
            return None
        source_xy = np.float32([source_points[m.queryIdx].pt for m in good])
        destination_xy = np.float32(
            [destination_points[m.trainIdx].pt for m in good]
        )
        homography_small, mask = cv2.findHomography(
            source_xy,
            destination_xy,
            cv2.RANSAC,
            self.config.ransac_threshold,
            maxIters=2000,
            confidence=0.995,
        )
        if homography_small is None or mask is None:
            return None
        inliers = int(np.count_nonzero(mask))
        inlier_ratio = inliers / max(len(good), 1)
        if (
            inliers < self.config.min_inliers
            or inlier_ratio < self.config.min_inlier_ratio
        ):
            return None
        homography = (
            np.linalg.inv(destination_scale)
            @ homography_small.astype(np.float64)
            @ source_scale
        )
        if not np.all(np.isfinite(homography)) or abs(homography[2, 2]) < 1e-10:
            return None
        homography /= homography[2, 2]
        return Registration(homography, len(good), inliers, inlier_ratio)


def _center_motion(homography: np.ndarray, frame_size: tuple[int, int]) -> np.ndarray:
    width, height = frame_size
    x, y = width * 0.5, height * 0.5
    h = homography / max(abs(homography[2, 2]), 1e-12)
    denominator = h[2, 0] * x + h[2, 1] * y + h[2, 2]
    numerator_x = h[0, 0] * x + h[0, 1] * y + h[0, 2]
    numerator_y = h[1, 0] * x + h[1, 1] * y + h[1, 2]
    mapped_x = numerator_x / denominator
    mapped_y = numerator_y / denominator
    du_dx = (h[0, 0] * denominator - h[2, 0] * numerator_x) / denominator**2
    dv_dx = (h[1, 0] * denominator - h[2, 0] * numerator_y) / denominator**2
    angle = float(np.arctan2(dv_dx, du_dx))
    diagonal = max(float(np.hypot(width, height)), 1.0)
    return np.array(
        [(mapped_x - x) / diagonal, (mapped_y - y) / diagonal, angle],
        dtype=np.float64,
    )


def _fill_missing(values: np.ndarray) -> Optional[np.ndarray]:
    if len(values) < 8:
        return None
    result = values.copy()
    locations = np.arange(len(result))
    for column in range(result.shape[1]):
        valid = np.isfinite(result[:, column])
        if np.count_nonzero(valid) < max(6, round(len(result) * 0.50)):
            return None
        result[:, column] = np.interp(
            locations, locations[valid], result[valid, column]
        )
    return result


def camera_path(registrations: list[Optional[Registration]], frame_size: tuple[int, int]):
    steps = np.full((len(registrations), 3), np.nan, dtype=np.float64)
    for index, registration in enumerate(registrations):
        if registration is not None:
            steps[index] = _center_motion(registration.homography, frame_size)
    steps = _fill_missing(steps)
    if steps is None:
        return None
    steps[:, 2] = np.unwrap(steps[:, 2])
    return np.vstack([np.zeros((1, 3)), np.cumsum(steps, axis=0)])


def composed_similarity_path(registrations: list[Optional[Registration]],
                             frame_size: tuple[int, int]) -> Optional[np.ndarray]:
    """Compose local similarities derived from independent homographies."""
    center = np.asarray(frame_size, dtype=float) / 2
    diagonal = float(np.hypot(*frame_size))
    steps = np.full((len(registrations), 4), np.nan)
    for index, registration in enumerate(registrations):
        if registration is None:
            continue
        h = registration.homography
        mapped = h @ np.r_[center, 1.]
        if abs(mapped[2]) < 1e-10:
            continue
        destination = mapped[:2] / mapped[2]
        jacobian = (h[:2, :2] - np.outer(destination, h[2, :2])) / mapped[2]
        # Orthogonal projection onto the matrices representing oriented
        # similarities. Discard perspective and shear before chaining.
        a = (jacobian[0, 0] + jacobian[1, 1]) / 2
        b = (jacobian[1, 0] - jacobian[0, 1]) / 2
        scale = np.hypot(a, b)
        if np.linalg.det(jacobian) <= 0 or scale < 1e-10:
            continue
        steps[index] = [*(destination - center), np.arctan2(b, a), np.log(scale)]
    steps = _fill_missing(steps)
    if steps is None:
        return None
    point = np.zeros(2)
    path = np.zeros((len(steps) + 1, 3))
    for index, (x, y, angle, log_scale) in enumerate(steps, start=1):
        cosine, sine = np.cos(angle), np.sin(angle)
        linear = np.array([[cosine, -sine], [sine, cosine]]) * np.exp(log_scale)
        point = linear @ point + [x, y]
        path[index] = [*(point / diagonal), path[index - 1, 2] + angle]
    return path


def _similarity_steps(registrations: list[Optional[Registration]],
                      frame_size: tuple[int, int]) -> np.ndarray:
    """Per-step oriented similarity (dx, dy, angle, log scale) about the frame center."""
    center = np.asarray(frame_size, dtype=float) / 2
    steps = np.full((len(registrations), 4), np.nan)
    for index, registration in enumerate(registrations):
        if registration is None:
            continue
        h = registration.homography
        mapped = h @ np.r_[center, 1.]
        if abs(mapped[2]) < 1e-10:
            continue
        destination = mapped[:2] / mapped[2]
        jacobian = (h[:2, :2] - np.outer(destination, h[2, :2])) / mapped[2]
        a = (jacobian[0, 0] + jacobian[1, 1]) / 2
        b = (jacobian[1, 0] - jacobian[0, 1]) / 2
        scale = np.hypot(a, b)
        if np.linalg.det(jacobian) <= 0 or scale < 1e-10:
            continue
        steps[index] = [*(destination - center), np.arctan2(b, a), np.log(scale)]
    return steps


def local_composed_path_metrics(registrations: list[Optional[Registration]],
                                frame_size: tuple[int, int], fps: float) -> dict[str, float]:
    """Frame-local composed-similarity jitter, free of the global path's lever arm.

    ``composed_similarity_path`` expresses every pose in frame-0 pixels. After a
    long pan or accumulated scale drift, small per-step rotation/scale estimates
    move that far-away point by tens to thousands of pixels, so jitter depends on
    where the clip started. Here each frame k is scored in its own coordinates:
    the poses of the frames in its smoothing window (same Gaussian kernel and
    reflected ends as ``high_frequency_residual``) and its two neighbours (shock)
    are composed relative to frame k. Rotation coupling is kept; the lever arm is
    bounded by the motion within half a second.
    """
    nan = {"hf": float("nan"), "translation_hf": float("nan"),
           "rotation_hf": float("nan"), "shock_p95_px": float("nan")}
    steps = _fill_missing(_similarity_steps(registrations, frame_size))
    if steps is None or len(steps) + 1 < 12:
        return nan
    diagonal = float(np.hypot(*frame_size))
    count = len(steps) + 1
    poses = np.empty((count, 3, 3))
    poses[0] = np.eye(3)
    for index, (x, y, angle, log_scale) in enumerate(steps, start=1):
        step = np.eye(3)
        cosine, sine = np.cos(angle), np.sin(angle)
        step[:2, :2] = np.array([[cosine, -sine], [sine, cosine]]) * np.exp(log_scale)
        step[:2, 2] = [x, y]
        poses[index] = step @ poses[index - 1]
    inverses = np.linalg.inv(poses)
    radius = max(2, round(max(fps, 1.0) * 0.5))
    offsets = np.arange(-radius, radius + 1)
    sigma = max(radius / 2.5, 1.0)
    kernel = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)

    def reflect(index):
        index = np.abs(index)
        return np.where(index >= count, 2 * (count - 1) - index, index)

    residual = np.empty((count, 3))
    shocks = []
    for k in range(count):
        relative = poses[reflect(k + offsets)] @ inverses[k]
        local = np.column_stack([relative[:, 0, 2] / diagonal, relative[:, 1, 2] / diagonal,
                                 np.arctan2(relative[:, 1, 0], relative[:, 0, 0])])
        residual[k] = -(kernel @ local)
        if 0 < k < count - 1:
            acceleration = local[radius + 1] + local[radius - 1]
            shocks.append(float(np.linalg.norm([acceleration[0], acceleration[1],
                                                0.5 * acceleration[2]]) * diagonal))
    equivalent = np.column_stack([residual[:, :2], residual[:, 2] * 0.5])
    return {
        "hf": float(np.sqrt(np.mean(np.sum(equivalent * equivalent, axis=1)))),
        "translation_hf": float(np.sqrt(np.mean(np.sum(residual[:, :2] ** 2, axis=1)))),
        "rotation_hf": float(np.sqrt(np.mean((residual[:, 2] * 0.5) ** 2))),
        "shock_p95_px": float(np.percentile(shocks, 95)),
    }


def _fft_low_frequency_ratio(signal: np.ndarray) -> float:
    """Ratio of FFT components 2--6 to all non-DC components."""
    if len(signal) < 12:
        return float("nan")
    amplitudes = np.abs(np.fft.rfft(np.asarray(signal, dtype=np.float64)))
    if len(amplitudes) <= 2:
        return float("nan")
    denominator = float(np.sum(amplitudes[1:]))
    if denominator <= 1e-12:
        return 1.0
    return float(np.clip(np.sum(amplitudes[1:6]) / denominator, 0.0, 1.0))


def stability_score(path: Optional[np.ndarray]) -> float:
    """DOF/WACV-style mean translation/rotation frequency score."""
    if path is None:
        return float("nan")
    translation = np.linalg.norm(path[:, :2], axis=1)
    rotation = path[:, 2]
    return float(
        np.nanmean(
            [_fft_low_frequency_ratio(translation), _fft_low_frequency_ratio(rotation)]
        )
    )


def paper_style_stability_score(path: Optional[np.ndarray]) -> float:
    """LightStab-style S: low-frequency FFT energy, weaker motion component.

    The published description does not specify its exact translation scalar;
    this implementation uses the norm of the estimated x/y camera path.
    """
    if path is None or len(path) < 12:
        return float("nan")
    ratios = []
    for signal in (np.linalg.norm(path[:, :2], axis=1), path[:, 2]):
        energy = np.abs(np.fft.rfft(np.asarray(signal, dtype=np.float64))) ** 2
        total = float(np.sum(energy[1:]))
        ratios.append(1.0 if total <= 1e-24 else float(np.sum(energy[1:6]) / total))
    return float(np.clip(min(ratios), 0.0, 1.0))


def high_frequency_residual(
    path: Optional[np.ndarray], fps: float
) -> Optional[np.ndarray]:
    """Return the high-pass path residual used by diagnostic metrics."""
    if path is None or len(path) < 12:
        return None
    radius = max(2, round(max(fps, 1.0) * 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    sigma = max(radius / 2.5, 1.0)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    smooth = np.empty_like(path)
    for axis in range(path.shape[1]):
        padded = np.pad(path[:, axis], radius, mode="reflect")
        smooth[:, axis] = np.convolve(padded, kernel, mode="valid")
    return path - smooth


def high_frequency_path_components(
    path: Optional[np.ndarray], fps: float
) -> tuple[float, float]:
    """Return translation and edge-equivalent rotation RMS separately."""
    residual = high_frequency_residual(path, fps)
    if residual is None:
        return float("nan"), float("nan")
    translation = float(np.sqrt(np.mean(np.sum(residual[:, :2] ** 2, axis=1))))
    rotation = float(np.sqrt(np.mean((residual[:, 2] * 0.5) ** 2)))
    return translation, rotation


def high_frequency_path_rms(path: Optional[np.ndarray], fps: float) -> float:
    """High-pass path RMS used only as a clearly named secondary diagnostic."""
    residual = high_frequency_residual(path, fps)
    if residual is None:
        return float("nan")
    # Rotation is converted to an approximate normalized edge displacement.
    equivalent = np.column_stack([residual[:, :2], residual[:, 2] * 0.5])
    return float(np.sqrt(np.mean(np.sum(equivalent * equivalent, axis=1))))


def motion_shock_p95_px(path: Optional[np.ndarray], frame_size: tuple[int, int]) -> float:
    """P95 frame-to-frame path acceleration, with rotation in edge pixels."""
    if path is None or len(path) < 3:
        return float("nan")
    acceleration = np.diff(path, n=2, axis=0)
    diagonal = max(float(np.hypot(*frame_size)), 1.0)
    edge_equivalent = np.column_stack(
        [acceleration[:, :2], 0.5 * acceleration[:, 2]]
    ) * diagonal
    return float(np.percentile(np.linalg.norm(edge_equivalent, axis=1), 95))


def fov_and_distortion(homography: np.ndarray) -> tuple[float, float]:
    """Literature-compatible linear FOV ratio and affine anisotropy score."""
    affine = homography[:2, :2]
    singular = np.linalg.svd(affine, compute_uv=False)
    if singular[0] <= 1e-12 or singular[-1] <= 1e-12:
        return float("nan"), float("nan")
    scale = float(np.sqrt(affine[0, 0] ** 2 + affine[0, 1] ** 2))
    fov = float(np.clip(1.0 / max(scale, 1e-12), 0.0, 1.0))
    distortion = float(np.clip(singular[-1] / singular[0], 0.0, 1.0))
    return fov, distortion


def _rectangle_overlap_area(polygon: np.ndarray, width: float, height: float) -> float:
    """Area of a convex polygon clipped to the rectangle [0, width] x [0, height].

    Sutherland-Hodgman clipping. Replaces cv2.intersectConvexConvex, which
    returns wrong areas (down to ~25%) when edges nearly coincide, e.g. for the
    near-identity homographies of a frame registered against itself.
    """
    points = [tuple(map(float, point)) for point in polygon]
    for axis, limit, keep_below in ((0, 0.0, False), (0, width, True), (1, 0.0, False), (1, height, True)):
        if not points:
            return 0.0
        inside = (lambda q: q[axis] <= limit) if keep_below else (lambda q: q[axis] >= limit)
        clipped = []
        for index, current in enumerate(points):
            previous = points[index - 1]
            if inside(current):
                if not inside(previous):
                    clipped.append(_axis_crossing(previous, current, axis, limit))
                clipped.append(current)
            elif inside(previous):
                clipped.append(_axis_crossing(previous, current, axis, limit))
        points = clipped
    if len(points) < 3:
        return 0.0
    xs = np.array([q[0] for q in points])
    ys = np.array([q[1] for q in points])
    return float(abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0)


def _axis_crossing(a: tuple, b: tuple, axis: int, limit: float) -> tuple:
    t = (limit - a[axis]) / (b[axis] - a[axis])
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def geometric_coverage(
    homography: np.ndarray,
    source_size: tuple[int, int],
    destination_size: tuple[int, int],
) -> tuple[float, float]:
    """Return valid output coverage and retained original source area.

    Unlike the conventional scale-only FOV ratio, these polygon-overlap metrics
    penalize translations/rotations that expose reflected or replicated borders.
    """
    source_width, source_height = source_size
    destination_width, destination_height = destination_size
    source_polygon = np.float32(
        [[0, 0], [source_width, 0], [source_width, source_height], [0, source_height]]
    )
    destination_polygon = np.float32(
        [
            [0, 0],
            [destination_width, 0],
            [destination_width, destination_height],
            [0, destination_height],
        ]
    )
    mapped_source = cv2.perspectiveTransform(
        source_polygon.reshape(1, -1, 2), homography.astype(np.float64)
    ).reshape(-1, 2)
    valid_area = _rectangle_overlap_area(mapped_source, destination_width, destination_height)
    inverse = np.linalg.inv(homography)
    mapped_destination = cv2.perspectiveTransform(
        destination_polygon.reshape(1, -1, 2), inverse.astype(np.float64)
    ).reshape(-1, 2)
    retained_area = _rectangle_overlap_area(mapped_destination, source_width, source_height)
    valid_ratio = float(
        np.clip(valid_area / max(destination_width * destination_height, 1), 0.0, 1.0)
    )
    retained_ratio = float(
        np.clip(retained_area / max(source_width * source_height, 1), 0.0, 1.0)
    )
    return valid_ratio, retained_ratio


def tile_correlation(
    source: np.ndarray,
    destination: np.ndarray,
    homography: np.ndarray,
    config: EvaluatorConfig,
) -> float:
    height, width = destination.shape[:2]
    aligned = cv2.warpPerspective(
        source,
        homography.astype(np.float64),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    destination_gray = cv2.cvtColor(destination, cv2.COLOR_BGR2GRAY)
    margin_x = round(width * config.tile_inner_crop)
    margin_y = round(height * config.tile_inner_crop)
    correlations = []
    for row in range(config.tile_rows):
        y0 = margin_y + (height - 2 * margin_y) * row // config.tile_rows
        y1 = margin_y + (height - 2 * margin_y) * (row + 1) // config.tile_rows
        for column in range(config.tile_cols):
            x0 = margin_x + (width - 2 * margin_x) * column // config.tile_cols
            x1 = margin_x + (width - 2 * margin_x) * (column + 1) // config.tile_cols
            first = aligned_gray[y0:y1, x0:x1].astype(np.float64).ravel()
            second = destination_gray[y0:y1, x0:x1].astype(np.float64).ravel()
            if len(first) < 16 or np.std(first) < 1e-6 or np.std(second) < 1e-6:
                continue
            correlations.append(float(np.corrcoef(first, second)[0, 1]))
    return float(np.mean(correlations)) if correlations else float("nan")


def _open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open {path}")
    return capture


def evaluate_triplet(
    input_path: Path,
    output_path: Path,
    reference_path: Optional[Path],
    config: EvaluatorConfig,
    max_frames: int = 0,
) -> dict:
    estimator = IndependentHomographyEstimator(config)
    input_capture = _open_video(input_path)
    output_capture = _open_video(output_path)
    reference_capture = _open_video(reference_path) if reference_path else None
    fps = input_capture.get(cv2.CAP_PROP_FPS) or 30.0
    temporal_input: list[Optional[Registration]] = []
    temporal_output: list[Optional[Registration]] = []
    temporal_reference: list[Optional[Registration]] = []
    spatial: list[Optional[Registration]] = []
    fov_values: list[float] = []
    valid_output_values: list[float] = []
    retained_source_values: list[float] = []
    distortion_values: list[float] = []
    correlations: list[float] = []
    previous_input = previous_output = previous_reference = None
    frames = 0
    input_size = (0, 0)
    try:
        while True:
            input_ok, input_frame = input_capture.read()
            output_ok, output_frame = output_capture.read()
            if not input_ok or not output_ok or input_frame is None or output_frame is None:
                break
            reference_frame = None
            if reference_capture is not None:
                reference_ok, reference_frame = reference_capture.read()
                if not reference_ok or reference_frame is None:
                    reference_frame = None
            input_size = (input_frame.shape[1], input_frame.shape[0])
            if previous_input is not None:
                temporal_input.append(estimator.estimate(previous_input, input_frame))
                temporal_output.append(estimator.estimate(previous_output, output_frame))
                if previous_reference is not None and reference_frame is not None:
                    temporal_reference.append(
                        estimator.estimate(previous_reference, reference_frame)
                    )
            if frames % max(config.spatial_stride, 1) == 0:
                registration = estimator.estimate(input_frame, output_frame)
                spatial.append(registration)
                if registration is not None:
                    fov, distortion = fov_and_distortion(registration.homography)
                    fov_values.append(fov)
                    distortion_values.append(distortion)
                    try:
                        valid_output, retained_source = geometric_coverage(
                            registration.homography,
                            input_size,
                            (output_frame.shape[1], output_frame.shape[0]),
                        )
                        if np.isfinite(valid_output) and np.isfinite(retained_source):
                            valid_output_values.append(valid_output)
                            retained_source_values.append(retained_source)
                    except (cv2.error, np.linalg.LinAlgError, ValueError):
                        pass
                    correlations.append(
                        tile_correlation(
                            input_frame,
                            output_frame,
                            registration.homography,
                            config,
                        )
                    )
            previous_input = input_frame
            previous_output = output_frame
            previous_reference = reference_frame
            frames += 1
            if max_frames and frames >= max_frames:
                break
    finally:
        input_capture.release()
        output_capture.release()
        if reference_capture is not None:
            reference_capture.release()
    if frames < 12:
        raise RuntimeError(f"only {frames} paired frames were readable")
    input_path_values = camera_path(temporal_input, input_size)
    output_path_values = camera_path(temporal_output, input_size)
    reference_path_values = camera_path(temporal_reference, input_size)
    input_hf = high_frequency_path_rms(input_path_values, fps)
    output_hf = high_frequency_path_rms(output_path_values, fps)
    # Pure zoom changes measured translation in output pixels. Express it in
    # approximate source-image coordinates as a separate diagnostic. The median
    # spatial FOV is appropriate for fixed-zoom variants; it is not an exact
    # correction for time-varying zoom or perspective.
    median_fov = float(np.nanmedian(fov_values)) if fov_values else float("nan")
    source_scaled_output_path = None
    if output_path_values is not None and np.isfinite(median_fov):
        source_scaled_output_path = output_path_values.copy()
        source_scaled_output_path[:, :2] *= median_fov
    source_scaled_output_hf = high_frequency_path_rms(source_scaled_output_path, fps)
    input_shock = motion_shock_p95_px(input_path_values, input_size)
    output_shock = motion_shock_p95_px(output_path_values, input_size)
    source_scaled_output_shock = motion_shock_p95_px(
        source_scaled_output_path, input_size
    )
    input_translation_hf, input_rotation_hf = high_frequency_path_components(
        input_path_values, fps
    )
    output_translation_hf, output_rotation_hf = high_frequency_path_components(
        output_path_values, fps
    )
    reduction = (
        100.0 * (1.0 - output_hf / max(input_hf, 1e-12))
        if np.isfinite(input_hf) and np.isfinite(output_hf)
        else float("nan")
    )
    valid_input = sum(value is not None for value in temporal_input)
    valid_output = sum(value is not None for value in temporal_output)
    valid_spatial = sum(value is not None for value in spatial)
    return {
        "frames": frames,
        "fps": float(fps),
        "temporal_registration_fraction_input": valid_input / max(len(temporal_input), 1),
        "temporal_registration_fraction_output": valid_output / max(len(temporal_output), 1),
        "spatial_registration_fraction": valid_spatial / max(len(spatial), 1),
        "stability_score": stability_score(output_path_values),
        "paper_style_stability_score": paper_style_stability_score(output_path_values),
        "input_stability_score": stability_score(input_path_values),
        "reference_stability_score": stability_score(reference_path_values),
        "independent_hf_reduction_percent": float(reduction),
        "input_hf_rms": float(input_hf),
        "output_hf_rms": float(output_hf),
        "fov_normalized_output_hf_rms": float(source_scaled_output_hf),
        "fov_normalized_hf_reduction_percent": float(
            100.0 * (1.0 - source_scaled_output_hf / max(input_hf, 1e-12))
        ),
        "translation_hf_reduction_percent": float(
            100.0 * (1.0 - output_translation_hf / max(input_translation_hf, 1e-12))
        ),
        "rotation_hf_reduction_percent": float(
            100.0 * (1.0 - output_rotation_hf / max(input_rotation_hf, 1e-12))
        ),
        "input_motion_shock_p95_px": float(input_shock),
        "output_motion_shock_p95_px": float(output_shock),
        "fov_normalized_output_motion_shock_p95_px": float(source_scaled_output_shock),
        "motion_shock_reduction_percent": float(
            100.0 * (1.0 - output_shock / max(input_shock, 1e-12))
        ),
        "fov_normalized_motion_shock_reduction_percent": float(
            100.0 * (1.0 - source_scaled_output_shock / max(input_shock, 1e-12))
        ),
        "fov_ratio_mean": float(np.nanmean(fov_values)) if fov_values else float("nan"),
        "fov_ratio_p05": float(np.nanpercentile(fov_values, 5)) if fov_values else float("nan"),
        "valid_output_coverage_mean": float(np.mean(valid_output_values)) if valid_output_values else float("nan"),
        "valid_output_coverage_p05": float(np.percentile(valid_output_values, 5)) if valid_output_values else float("nan"),
        "retained_source_area_mean": float(np.mean(retained_source_values)) if retained_source_values else float("nan"),
        "retained_source_area_p05": float(np.percentile(retained_source_values, 5)) if retained_source_values else float("nan"),
        "distortion_score_min": float(np.nanmin(distortion_values)) if distortion_values else float("nan"),
        "distortion_score_p05": float(np.nanpercentile(distortion_values, 5)) if distortion_values else float("nan"),
        "tile_correlation_mean": float(np.nanmean(correlations)) if correlations else float("nan"),
    }


def _resolve(value: str, base: Path) -> Optional[Path]:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="CSV with id,input,output,split,category")
    parser.add_argument("--output-dir", default="results/paper-metrics")
    parser.add_argument("--method", default="", help="method label override")
    parser.add_argument("--split", default="")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N rows")
    parser.add_argument("--spatial-stride", type=int, default=1)
    parser.add_argument("--estimate-width", type=int, default=640)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="independent video-evaluation processes (default: 1)",
    )
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        help="skip paired-reference temporal registration for diagnostic runs",
    )
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True,
        help="checkpoint each video and reuse successful rows (default: true)",
    )
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def _finite_values(rows: list[dict], metric: str) -> np.ndarray:
    values = []
    for row in rows:
        if row.get("status") != "ok":
            continue
        try:
            value = float(row[metric])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)
    return np.asarray(values, dtype=np.float64)


def summarize(rows: list[dict], seed: int = 2026, samples: int = 5000) -> dict:
    result = {
        "videos_total": len(rows),
        "videos_successful": sum(row.get("status") == "ok" for row in rows),
        "metric_protocol": (
            "Output videos reopened; ORB+RANSAC homographies; frequency-domain "
            "stability uses non-DC FFT components 2--6; video is statistical unit. "
            "Source-scale HF and shock diagnostics use median spatial FOV; "
            "shock is p95 framewise path acceleration in edge-equivalent pixels."
        ),
    }
    rng = np.random.default_rng(seed)
    for metric in SUMMARY_METRICS:
        values = _finite_values(rows, metric)
        if not len(values):
            continue
        draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
        result[metric] = {
            "n": int(len(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "bootstrap_mean_ci95": [
                float(np.percentile(draws, 2.5)),
                float(np.percentile(draws, 97.5)),
            ],
        }
    return result


def write_per_video(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field, "") for field in RESULT_FIELDS} for row in rows
        )
    temporary.replace(path)


def evaluate_entry(
    entry: dict[str, str],
    method: str,
    manifest_parent: Path,
    config: EvaluatorConfig,
    max_frames: int,
    skip_reference: bool,
    fail_fast: bool,
) -> dict:
    cv2.setNumThreads(1)
    row = {
        "id": entry["id"],
        "split": entry["split"],
        "category": entry["category"],
        "method": method or entry.get("method", "unknown"),
        "input": entry["input"],
        "output": entry["output"],
        "reference": entry.get("reference", ""),
        "status": "ok",
        "error": "",
    }
    try:
        row.update(
            evaluate_triplet(
                _resolve(entry["input"], manifest_parent),
                _resolve(entry["output"], manifest_parent),
                None
                if skip_reference
                else _resolve(entry.get("reference", ""), manifest_parent),
                config,
                max_frames,
            )
        )
    except Exception as error:
        if fail_fast:
            raise
        row["status"] = "failed"
        row["error"] = str(error)
    return row


def main() -> None:
    args = parse_args()
    manifest = Path(args.manifest).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    required = {"id", "input", "output", "split", "category"}
    if not entries or not required.issubset(entries[0]):
        raise ValueError(f"manifest must contain {sorted(required)}")
    if args.split:
        entries = [row for row in entries if row["split"] == args.split]
    if args.limit:
        entries = entries[: args.limit]
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    config = EvaluatorConfig(
        estimate_width=args.estimate_width,
        spatial_stride=max(args.spatial_stride, 1),
    )
    per_video = output_dir / "per_video.csv"
    existing = {}
    if args.resume and per_video.is_file():
        with per_video.open(newline="", encoding="utf-8") as handle:
            existing = {
                row["id"]: row for row in csv.DictReader(handle)
                if row.get("status") == "ok" and row.get("paper_style_stability_score")
                and row.get("valid_output_coverage_mean")
                and row.get("fov_normalized_hf_reduction_percent")
                and row.get("output_motion_shock_p95_px")
                and row.get("fov_normalized_output_motion_shock_p95_px")
            }
        if existing:
            print(f"Resuming with {len(existing)} successful videos", flush=True)
    results_by_id = dict(existing)
    pending = [
        (index, entry)
        for index, entry in enumerate(entries, start=1)
        if entry["id"] not in existing
    ]
    for index, entry in enumerate(entries, start=1):
        if entry["id"] in existing:
            print(f"[{index}/{len(entries)}] {entry['id']} (cached)", flush=True)

    def checkpoint(row: dict, index: int) -> None:
        print(f"[{index}/{len(entries)}] {row['id']}", flush=True)
        results_by_id[row["id"]] = row
        checkpoint_rows = [
            results_by_id[candidate["id"]]
            for candidate in entries
            if candidate["id"] in results_by_id
        ]
        write_per_video(per_video, checkpoint_rows)

    arguments = (
        args.method,
        manifest.parent,
        config,
        args.max_frames,
        args.skip_reference,
        args.fail_fast,
    )
    if args.workers == 1:
        for index, entry in pending:
            checkpoint(evaluate_entry(entry, *arguments), index)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(evaluate_entry, entry, *arguments): index
                for index, entry in pending
            }
            for future in as_completed(futures):
                checkpoint(future.result(), futures[future])
    rows = [results_by_id[entry["id"]] for entry in entries if entry["id"] in results_by_id]
    write_per_video(per_video, rows)
    summary = summarize(rows)
    summary["metadata"] = {
        "manifest": str(manifest),
        "evaluator": asdict(config),
        "opencv": cv2.__version__,
        "max_frames": args.max_frames,
        "skip_reference": args.skip_reference,
        "workers": args.workers,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Per-video metrics: {per_video}")
    print(f"Summary: {output_dir / 'summary.json'}")
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit("one or more videos failed; see per_video.csv")


if __name__ == "__main__":
    main()

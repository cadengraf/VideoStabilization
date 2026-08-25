from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, pi
from time import perf_counter
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import StabilizerConfig


IDENTITY_3 = np.eye(3, dtype=np.float64)


def as_homogeneous(matrix: np.ndarray) -> np.ndarray:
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
    return reference + ((value - reference + pi) % (2.0 * pi) - pi)


@dataclass
class MotionEstimate:
    matrix: np.ndarray
    accepted: bool
    method: str
    confidence: float
    tracks: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    coverage: float = 0.0
    reprojection_error: float = 0.0
    fb_error: float = 0.0
    phase_response: float = 0.0
    scene_cut: bool = False

    @classmethod
    def identity(cls, method: str, scene_cut: bool = False) -> "MotionEstimate":
        return cls(
            matrix=IDENTITY_3.copy(),
            accepted=False,
            method=method,
            confidence=0.0,
            scene_cut=scene_cut,
        )


class GridMotionEstimator:
    """Sparse global-motion estimator with quality gates and phase fallback."""

    def __init__(self, config: StabilizerConfig):
        self.config = config.motion
        self._hann: Optional[np.ndarray] = None
        self._hann_shape: Optional[Tuple[int, int]] = None

    def prepare(self, frame: np.ndarray) -> Tuple[np.ndarray, float]:
        height, width = frame.shape[:2]
        scale = min(
            self.config.estimate_width / max(width, 1),
            self.config.estimate_height / max(height, 1),
            1.0,
        )
        size = (max(2, round(width * scale)), max(2, round(height * scale)))
        small = (
            frame
            if size == (width, height)
            else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        )
        if small.ndim == 2:
            gray = small
        else:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return gray, scale

    def estimate(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        if previous.shape != current.shape:
            return MotionEstimate.identity("resolution-change")
        if self._is_scene_cut(previous, current):
            return MotionEstimate.identity("scene-cut", scene_cut=True)

        points = self._distributed_features(previous)
        feature_estimate = self._estimate_features(
            previous,
            current,
            points,
            frame_size,
        )
        if feature_estimate.accepted:
            return feature_estimate
        if self.config.phase_fallback:
            phase_estimate = self._estimate_phase(previous, current, frame_size)
            if phase_estimate.accepted:
                phase_estimate.tracks = feature_estimate.tracks
                phase_estimate.inliers = feature_estimate.inliers
                phase_estimate.inlier_ratio = feature_estimate.inlier_ratio
                phase_estimate.coverage = feature_estimate.coverage
                return phase_estimate
            feature_estimate.phase_response = phase_estimate.phase_response
        return feature_estimate

    def _feature_mask(self, gray: np.ndarray) -> Optional[np.ndarray]:
        fraction = self.config.center_ignore_fraction
        if fraction <= 0:
            return None
        height, width = gray.shape
        ignore_width = round(width * fraction)
        ignore_height = round(height * fraction)
        left = (width - ignore_width) // 2
        top = (height - ignore_height) // 2
        mask = np.full_like(gray, 255)
        mask[top : top + ignore_height, left : left + ignore_width] = 0
        return mask

    def _distributed_features(self, gray: np.ndarray) -> Optional[np.ndarray]:
        cfg = self.config
        candidates = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=max(cfg.max_features * 3, cfg.max_features),
            qualityLevel=cfg.quality_level,
            minDistance=cfg.min_distance,
            blockSize=5,
            mask=self._feature_mask(gray),
        )
        if candidates is None:
            return None

        height, width = gray.shape
        buckets = [[] for _ in range(cfg.grid_rows * cfg.grid_cols)]
        for point in candidates.reshape(-1, 2):
            column = min(cfg.grid_cols - 1, int(point[0] * cfg.grid_cols / width))
            row = min(cfg.grid_rows - 1, int(point[1] * cfg.grid_rows / height))
            bucket = buckets[row * cfg.grid_cols + column]
            if len(bucket) < cfg.max_features_per_cell:
                bucket.append(point)

        selected = [point for bucket in buckets for point in bucket]
        if not selected:
            return None
        return np.asarray(selected[: cfg.max_features], dtype=np.float32).reshape(-1, 1, 2)

    def _estimate_features(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        previous_points: Optional[np.ndarray],
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        cfg = self.config
        if previous_points is None or len(previous_points) < cfg.min_tracks:
            estimate = MotionEstimate.identity("insufficient-features")
            estimate.tracks = 0 if previous_points is None else len(previous_points)
            return estimate

        current_points, status, _ = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            previous_points,
            None,
            winSize=(cfg.lk_window, cfg.lk_window),
            maxLevel=cfg.lk_levels,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                24,
                0.02,
            ),
        )
        if current_points is None or status is None:
            return MotionEstimate.identity("lk-failed")
        good = status.ravel().astype(bool)
        fb_mean = 0.0

        if cfg.fb_check:
            back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(
                current,
                previous,
                current_points,
                None,
                winSize=(cfg.lk_window, cfg.lk_window),
                maxLevel=cfg.lk_levels,
                criteria=(
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    24,
                    0.02,
                ),
            )
            if back_points is None or back_status is None:
                return MotionEstimate.identity("backward-lk-failed")
            fb_errors = np.linalg.norm(
                previous_points.reshape(-1, 2) - back_points.reshape(-1, 2),
                axis=1,
            )
            good &= back_status.ravel().astype(bool)
            good &= fb_errors <= cfg.fb_max_error
            if np.any(good):
                fb_mean = float(np.mean(fb_errors[good]))

        tracks = int(np.count_nonzero(good))
        if tracks < cfg.min_tracks:
            estimate = MotionEstimate.identity("insufficient-tracks")
            estimate.tracks = tracks
            estimate.fb_error = fb_mean
            return estimate

        source = previous_points[good].reshape(-1, 2)
        destination = current_points[good].reshape(-1, 2)
        small_matrix, inlier_mask = cv2.estimateAffinePartial2D(
            source,
            destination,
            method=cv2.RANSAC,
            ransacReprojThreshold=cfg.ransac_threshold,
            maxIters=cfg.ransac_iterations,
            confidence=0.995,
            refineIters=10,
        )
        if small_matrix is None or inlier_mask is None:
            estimate = MotionEstimate.identity("ransac-failed")
            estimate.tracks = tracks
            estimate.fb_error = fb_mean
            return estimate

        inlier_good = inlier_mask.ravel().astype(bool)
        inliers = int(np.count_nonzero(inlier_good))
        ratio = inliers / max(tracks, 1)
        coverage = self._coverage(source[inlier_good], previous.shape)
        predicted = cv2.transform(
            source[inlier_good].reshape(-1, 1, 2),
            small_matrix,
        ).reshape(-1, 2)
        errors = np.linalg.norm(predicted - destination[inlier_good], axis=1)
        reprojection = float(np.median(errors)) if len(errors) else float("inf")
        small_h = as_homogeneous(small_matrix)
        small_height, small_width = previous.shape
        full_width, full_height = frame_size
        scale_x = small_width / max(full_width, 1)
        scale_y = small_height / max(full_height, 1)
        to_small = np.diag([scale_x, scale_y, 1.0])
        full_matrix = np.linalg.inv(to_small) @ small_h @ to_small
        params = centered_params(full_matrix, frame_size)
        scale_change = abs(exp(float(params[3])) - 1.0)

        plausible = (
            abs(params[0]) <= cfg.max_translation_fraction * full_width
            and abs(params[1]) <= cfg.max_translation_fraction * full_height
            and abs(np.degrees(params[2])) <= cfg.max_rotation_degrees
            and scale_change <= cfg.max_scale_change
        )
        quality_ok = (
            inliers >= cfg.min_inliers
            and ratio >= cfg.min_inlier_ratio
            and coverage >= cfg.min_coverage
            and reprojection <= cfg.max_reprojection_error
        )

        count_score = min(1.0, inliers / max(cfg.min_inliers * 2.0, 1.0))
        ratio_score = np.clip(
            (ratio - cfg.min_inlier_ratio) / max(1.0 - cfg.min_inlier_ratio, 1e-6),
            0.0,
            1.0,
        )
        coverage_score = np.clip(
            coverage / max(cfg.min_coverage * 2.0, 1e-6),
            0.0,
            1.0,
        )
        error_score = np.clip(
            1.0 - reprojection / max(cfg.max_reprojection_error, 1e-6),
            0.0,
            1.0,
        )
        confidence = float(
            0.25 * count_score
            + 0.30 * ratio_score
            + 0.25 * coverage_score
            + 0.20 * error_score
        )

        if not cfg.estimate_scale:
            params[3] = 0.0
            full_matrix = matrix_from_centered_params(params, frame_size)

        return MotionEstimate(
            matrix=full_matrix if plausible and quality_ok else IDENTITY_3.copy(),
            accepted=bool(plausible and quality_ok),
            method="features" if plausible and quality_ok else "features-rejected",
            confidence=confidence if plausible and quality_ok else 0.0,
            tracks=tracks,
            inliers=inliers,
            inlier_ratio=float(ratio),
            coverage=float(coverage),
            reprojection_error=reprojection,
            fb_error=fb_mean,
        )

    def _coverage(self, points: np.ndarray, shape: Tuple[int, int]) -> float:
        if len(points) == 0:
            return 0.0
        rows = self.config.grid_rows
        columns = self.config.grid_cols
        height, width = shape
        occupied = set()
        for x, y in points:
            column = min(columns - 1, max(0, int(x * columns / width)))
            row = min(rows - 1, max(0, int(y * rows / height)))
            occupied.add((row, column))
        return len(occupied) / float(rows * columns)

    def _estimate_phase(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        shape = previous.shape
        if self._hann is None or self._hann_shape != shape:
            self._hann = cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)
            self._hann_shape = shape
        shift, response = cv2.phaseCorrelate(
            previous.astype(np.float32),
            current.astype(np.float32),
            self._hann,
        )
        full_width, full_height = frame_size
        scale_x = shape[1] / max(full_width, 1)
        scale_y = shape[0] / max(full_height, 1)
        dx = float(shift[0]) / max(scale_x, 1e-8)
        dy = float(shift[1]) / max(scale_y, 1e-8)
        plausible = (
            abs(dx) <= self.config.max_translation_fraction * full_width
            and abs(dy) <= self.config.max_translation_fraction * full_height
        )
        accepted = bool(response >= self.config.phase_min_response and plausible)
        params = np.array([dx, dy, 0.0, 0.0], dtype=np.float64)
        return MotionEstimate(
            matrix=(
                matrix_from_centered_params(params, frame_size)
                if accepted
                else IDENTITY_3.copy()
            ),
            accepted=accepted,
            method="phase" if accepted else "phase-rejected",
            confidence=float(np.clip(response, 0.0, 1.0)) if accepted else 0.0,
            phase_response=float(response),
        )

    def _is_scene_cut(self, previous: np.ndarray, current: np.ndarray) -> bool:
        previous_hist = cv2.calcHist([previous], [0], None, [32], [0, 256])
        current_hist = cv2.calcHist([current], [0], None, [32], [0, 256])
        cv2.normalize(previous_hist, previous_hist)
        cv2.normalize(current_hist, current_hist)
        correlation = cv2.compareHist(
            previous_hist,
            current_hist,
            cv2.HISTCMP_CORREL,
        )
        mean_difference = float(
            np.mean(
                cv2.absdiff(
                    cv2.GaussianBlur(previous, (5, 5), 0),
                    cv2.GaussianBlur(current, (5, 5), 0),
                )
            )
        )
        return bool(
            correlation < self.config.scene_cut_histogram_correlation
            and mean_difference > self.config.scene_cut_mean_difference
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
        self.rotation_intent = 0.0
        self.initialized = False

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
            self.initialized = True
        else:
            normalization = np.array(
                [self.diagonal, self.diagonal, pi, 0.10],
                dtype=np.float64,
            )
            derivative = (pose - self.previous_pose) / max(dt, 1e-4) / normalization
            derivative_alpha = self._alpha(self.config.derivative_cutoff_hz, dt)
            self.filtered_derivative = (
                derivative_alpha * derivative
                + (1.0 - derivative_alpha) * self.filtered_derivative
            )
            effective_confidence = max(
                self.config.confidence_floor,
                min(1.0, confidence),
            )
            cutoff = self.config.min_cutoff_hz + (
                self.config.responsiveness
                * np.abs(self.filtered_derivative)
                * effective_confidence
            )
            if self.config.rotation_intent_enabled:
                # Use the low-pass angular derivative, not the instantaneous
                # frame step: alternating shake can have high per-frame speed
                # but near-zero directional intent.
                angular_rate_dps = abs(
                    np.degrees(self.filtered_derivative[2] * pi)
                )
                span = (
                    self.config.rotation_intent_full_dps
                    - self.config.rotation_intent_start_dps
                )
                rotation_target = float(
                    np.clip(
                        (angular_rate_dps - self.config.rotation_intent_start_dps)
                        / span,
                        0.0,
                        1.0,
                    )
                )
                # During a fast turn, a similarity fit can express much of the
                # image motion as center translation. The normalized persistent
                # translation rate is therefore supporting turn evidence.
                translation_rate = float(np.linalg.norm(self.filtered_derivative[:2]))
                translation_span = (
                    self.config.rotation_intent_translation_full_per_s
                    - self.config.rotation_intent_translation_start_per_s
                )
                translation_target = float(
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
                target_intent = max(rotation_target, translation_target)
                gate_cutoff = (
                    self.config.rotation_intent_cutoff_hz
                    if target_intent > self.rotation_intent
                    else self.config.derivative_cutoff_hz
                )
                gate_alpha = float(self._alpha(gate_cutoff, dt))
                self.rotation_intent += gate_alpha * (
                    target_intent - self.rotation_intent
                )
                intent_cutoff = self.config.min_cutoff_hz + self.rotation_intent * (
                    self.config.rotation_intent_cutoff_hz
                    - self.config.min_cutoff_hz
                )
                cutoff = np.maximum(cutoff, intent_cutoff)
            pose_alpha = self._alpha(cutoff, dt)
            self.filtered_pose = (
                pose_alpha * pose + (1.0 - pose_alpha) * self.filtered_pose
            )
            self.previous_pose = pose.copy()

        smooth_path = matrix_from_centered_params(self.filtered_pose, self.frame_size)
        correction = smooth_path @ np.linalg.inv(self.raw_path)
        correction = self._clamp_correction(correction)
        return correction, pose.copy(), self.filtered_pose.copy()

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

class AdaptiveCrop:
    def __init__(self, config: StabilizerConfig, frame_size: Tuple[int, int]):
        self.config = config.crop
        self.frame_size = frame_size
        self.zoom = self.config.min_zoom
        self.correction_fraction = 1.0

    def reset(self) -> None:
        self.zoom = self.config.min_zoom
        self.correction_fraction = 1.0

    def update(
        self,
        correction: np.ndarray,
    ) -> Tuple[np.ndarray, float, np.ndarray, float]:
        available_zoom = (
            self.config.max_zoom if self.config.adaptive else self.config.min_zoom
        )
        if self.config.constrain_correction:
            params = centered_params(correction, self.frame_size)
            fraction = self._maximum_scalar_fraction(params, available_zoom)
            correction = matrix_from_centered_params(
                params * fraction, self.frame_size
            )
            self.correction_fraction = fraction
        else:
            self.correction_fraction = 1.0
        target = self.config.min_zoom
        if self.config.adaptive:
            target = self._required_zoom(correction)
        if target > self.zoom:
            self.zoom = target
        else:
            rate = self.config.release_rate
            self.zoom += rate * (target - self.zoom)

        warp = self._zoom_matrix(self.zoom) @ correction
        return warp, self.zoom, correction, self.valid_ratio(warp)

    def _required_zoom(self, correction: np.ndarray) -> float:
        low = self.config.min_zoom
        high = self.config.max_zoom
        if self._is_feasible(self._zoom_matrix(low) @ correction):
            return low
        if not self._is_feasible(self._zoom_matrix(high) @ correction):
            return high
        for _ in range(14):
            middle = 0.5 * (low + high)
            if self._is_feasible(self._zoom_matrix(middle) @ correction):
                high = middle
            else:
                low = middle
        return high

    def _maximum_scalar_fraction(
        self,
        params: np.ndarray,
        available_zoom: float,
    ) -> float:
        full = matrix_from_centered_params(params, self.frame_size)
        if self._is_feasible(self._zoom_matrix(available_zoom) @ full):
            return 1.0
        low = 0.0
        high = 1.0
        for _ in range(14):
            middle = 0.5 * (low + high)
            candidate = matrix_from_centered_params(params * middle, self.frame_size)
            if self._is_feasible(self._zoom_matrix(available_zoom) @ candidate):
                low = middle
            else:
                high = middle
        return low

    def _zoom_matrix(self, zoom: float) -> np.ndarray:
        params = np.array([0.0, 0.0, 0.0, log(zoom)], dtype=np.float64)
        return matrix_from_centered_params(params, self.frame_size)

    def _source_polygon(self, padding: float = 0.0) -> np.ndarray:
        width, height = self.frame_size
        return np.array(
            [
                [padding, padding],
                [width - padding, padding],
                [width - padding, height - padding],
                [padding, height - padding],
            ],
            dtype=np.float32,
        )

    def _output_polygon(self) -> np.ndarray:
        return self._source_polygon(0.0)

    @staticmethod
    def _transform_polygon(polygon: np.ndarray, warp: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(
            polygon.reshape(1, -1, 2),
            warp.astype(np.float32),
        ).reshape(-1, 2)

    def _is_feasible(self, warp: np.ndarray) -> bool:
        transformed = self._transform_polygon(
            self._source_polygon(self.config.padding_pixels),
            warp,
        )
        output = self._output_polygon()
        for point in output:
            if cv2.pointPolygonTest(transformed, tuple(map(float, point)), False) < 0:
                return False
        return True

    def valid_ratio(self, warp: np.ndarray) -> float:
        transformed = self._transform_polygon(self._source_polygon(), warp)
        output = self._output_polygon()
        area, _ = cv2.intersectConvexConvex(transformed, output)
        width, height = self.frame_size
        return float(np.clip(area / max(width * height, 1), 0.0, 1.0))


class RiskAwareCorrection:
    """Attenuate a Sim(2) correction when it increases causal path shock.

    Every candidate is a scalar point on the requested global similarity warp;
    this controller cannot introduce local shear, perspective, or extra zoom.
    """

    def __init__(self, config: StabilizerConfig, frame_size: Tuple[int, int]):
        self.config = config.risk
        self.frame_size = frame_size
        self.diagonal = max(float(np.hypot(*frame_size)), 1.0)
        self.reset()

    def reset(self) -> None:
        self.raw_history: list[np.ndarray] = []
        self.output_history: list[np.ndarray] = []
        self.retention = 1.0
        self.score = 0.0
        self.raw_score = 0.0
        self.active = False
        self.raw_acceleration_px = 0.0
        self.corrected_acceleration_px = 0.0

    def _pixel_pose(self, pose: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        value = np.asarray(pose, dtype=np.float64).copy()
        if reference is not None:
            value[2] = unwrap_near(value[2], reference[2] / (0.5 * self.diagonal))
        return np.array(
            [
                value[0],
                value[1],
                value[2] * 0.5 * self.diagonal,
                value[3] * 0.5 * self.diagonal,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _acceleration(current: np.ndarray, history: list[np.ndarray]) -> float:
        if len(history) < 2:
            return 0.0
        return float(np.linalg.norm(current - 2.0 * history[-1] + history[-2]))

    def _candidate_pose(
        self,
        raw_matrix: np.ndarray,
        warp_params: np.ndarray,
        retention: float,
    ) -> np.ndarray:
        warp = matrix_from_centered_params(
            warp_params * retention,
            self.frame_size,
        )
        pose = centered_params(warp @ raw_matrix, self.frame_size)
        reference = self.output_history[-1] if self.output_history else None
        return self._pixel_pose(pose, reference)

    def update(
        self,
        requested_warp: np.ndarray,
        raw_pose: np.ndarray,
        turn_intent: float,
        projection_fraction: float,
    ) -> np.ndarray:
        if not self.config.enabled:
            self.active = False
            self.retention = 1.0
            self.score = 0.0
            self.raw_score = 0.0
            self.raw_acceleration_px = 0.0
            self.corrected_acceleration_px = 0.0
            return requested_warp

        raw_reference = self.raw_history[-1] if self.raw_history else None
        raw_value = self._pixel_pose(raw_pose, raw_reference)
        raw_matrix = matrix_from_centered_params(raw_pose, self.frame_size)
        warp_params = centered_params(requested_warp, self.frame_size)
        full_value = self._candidate_pose(raw_matrix, warp_params, 1.0)
        raw_acceleration = self._acceleration(raw_value, self.raw_history)
        full_acceleration = self._acceleration(full_value, self.output_history)
        self.raw_acceleration_px = raw_acceleration
        self.corrected_acceleration_px = full_acceleration

        intent = float(
            np.clip(
                (turn_intent - self.config.minimum_turn_intent)
                / max(1.0 - self.config.minimum_turn_intent, 1e-6),
                0.0,
                1.0,
            )
        )
        excess = max(
            0.0,
            full_acceleration - raw_acceleration - self.config.acceleration_floor_px,
        )
        acceleration_risk = float(
            np.clip(
                excess
                / max(
                    self.config.excess_acceleration_scale
                    * (raw_acceleration + self.config.acceleration_floor_px),
                    1e-6,
                ),
                0.0,
                1.0,
            )
        )
        projection_pressure = float(np.clip(1.0 - projection_fraction, 0.0, 1.0))
        self.raw_score = intent * max(
            acceleration_risk,
            self.config.projection_pressure_weight * projection_pressure,
        )
        score_rate = (
            self.config.score_attack_rate
            if self.raw_score > self.score
            else self.config.score_release_rate
        )
        self.score += score_rate * (self.raw_score - self.score)

        strength = float(
            np.clip(self.score / self.config.full_strength_score, 0.0, 1.0)
        )
        confidence_floor = 1.0 - strength * (1.0 - self.config.minimum_retention)
        maximum_candidate = min(1.0, self.retention + self.config.release_rate)
        minimum_candidate = max(
            self.config.minimum_retention,
            self.retention - self.config.attack_rate,
            min(confidence_floor, maximum_candidate),
        )
        best_retention = maximum_candidate
        if self.score > 1e-4 and len(self.output_history) >= 2:
            raw_velocity = raw_value - self.raw_history[-1]
            warp_value = np.array(
                [
                    warp_params[0],
                    warp_params[1],
                    warp_params[2] * 0.5 * self.diagonal,
                    warp_params[3] * 0.5 * self.diagonal,
                ],
                dtype=np.float64,
            )
            warp_scale = max(float(np.linalg.norm(warp_value)), 1e-6)
            best_cost = float("inf")
            for retention in np.linspace(
                minimum_candidate, maximum_candidate, self.config.grid_steps
            ):
                candidate = self._candidate_pose(
                    raw_matrix,
                    warp_params,
                    float(retention),
                )
                acceleration_cost = self._acceleration(candidate, self.output_history)
                velocity_cost = float(
                    np.linalg.norm((candidate - self.output_history[-1]) - raw_velocity)
                )
                abstention_cost = (1.0 - float(retention)) * warp_scale
                cost = (
                    acceleration_cost
                    + intent * self.config.velocity_weight * velocity_cost
                    + (1.0 - intent)
                    * self.config.retention_weight
                    * abstention_cost
                )
                if cost < best_cost:
                    best_cost = cost
                    best_retention = float(retention)

        # Emit the evaluated candidate directly. Candidate bounds make attack
        # and release rates hard per-frame limits, while the acceleration term
        # protects continuity at both edges of an abstention interval.
        self.retention = float(best_retention)
        safe_warp = matrix_from_centered_params(
            warp_params * self.retention,
            self.frame_size,
        )
        emitted = self._candidate_pose(
            raw_matrix,
            warp_params,
            self.retention,
        )
        self.raw_history.append(raw_value)
        self.output_history.append(emitted)
        self.raw_history = self.raw_history[-2:]
        self.output_history = self.output_history[-2:]
        self.active = bool(self.retention < 0.999)
        return safe_warp


@dataclass
class StabilizationResult:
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


class VideoStabilizer:
    """Stateful, causal video stabilizer suitable for live Jetson capture."""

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
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        self.trajectory = OneEuroTrajectory(self.config, self.frame_size)
        self.crop = AdaptiveCrop(self.config, self.frame_size)
        self.risk = RiskAwareCorrection(self.config, self.frame_size)
        self.failures = 0
        self.predicted_step.fill(0.0)
        self.previous_gray, _ = self.estimator.prepare(frame)

    def process(self, frame: np.ndarray, dt: Optional[float] = None) -> StabilizationResult:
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
        reset = False
        if motion.scene_cut:
            self.trajectory.reset()
            self.crop.reset()
            self.risk.reset()
            self.failures = 0
            self.predicted_step.fill(0.0)
            reset = True
        elif motion.accepted:
            self.failures = 0
            self.predicted_step = centered_params(motion.matrix, self.frame_size)
        else:
            self.failures += 1
            self.predicted_step *= self.config.smoothing.prediction_decay
            if self.failures >= self.config.smoothing.reset_after_failures:
                self.trajectory.reset()
                self.crop.reset()
                self.risk.reset()
                self.failures = 0
                self.predicted_step.fill(0.0)
                reset = True

        if reset:
            step = IDENTITY_3
        elif motion.accepted:
            step = motion.matrix
        else:
            step = matrix_from_centered_params(self.predicted_step, self.frame_size)
        correction, raw_pose, smooth_pose = self.trajectory.update(
            step,
            dt,
            motion.confidence,
        )
        warp, zoom, correction, valid_ratio = self.crop.update(correction)
        warp = self.risk.update(
            warp,
            raw_pose,
            self.trajectory.rotation_intent,
            self.crop.correction_fraction,
        )
        if self.config.risk.enabled:
            # The controller interpolates the complete global warp toward
            # identity. Decompose it only for telemetry; zoom can decrease but
            # can never exceed the crop policy's request.
            zoom = float(np.exp(np.log(zoom) * self.risk.retention))
            correction = np.linalg.inv(self.crop._zoom_matrix(zoom)) @ warp
        valid_ratio = self.crop.valid_ratio(warp)
        motion_ms = (perf_counter() - motion_start) * 1000.0

        warp_start = perf_counter()
        stabilized = cv2.warpAffine(
            frame,
            warp[:2].astype(np.float32),
            (width, height),
            flags=self._interpolation(),
            borderMode=self._border_mode(),
            borderValue=(0, 0, 0),
        )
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

    def _first_result(self, frame: np.ndarray, reset: bool) -> StabilizationResult:
        warp, zoom, correction, valid_ratio = self.crop.update(IDENTITY_3)
        height, width = frame.shape[:2]
        stabilized = cv2.warpAffine(
            frame,
            warp[:2].astype(np.float32),
            (width, height),
            flags=self._interpolation(),
            borderMode=self._border_mode(),
        )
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

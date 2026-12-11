"""Sparse, quality-gated global camera-motion estimation."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from time import perf_counter
from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import StabilizerConfig
from .transform_geometry import (
    IDENTITY_3,
    as_homogeneous,
    centered_params,
    matrix_from_centered_params,
)
from .quality_motion import fit_balanced_similarity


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
    feature_detection_ms: float = 0.0
    feature_tracking_ms: float = 0.0
    model_fit_ms: float = 0.0
    tracking_model_ms: float = 0.0
    phase_ms: float = 0.0
    learned_extraction_ms: float = 0.0
    learned_matching_ms: float = 0.0
    classical_tracks: int = 0
    learned_tracks: int = 0
    learned_used: bool = False
    # Model as fitted, before scale is dropped for correction. Image evidence
    # (the foreground guard's tile votes) should be checked against this.
    fitted_matrix: Optional[np.ndarray] = None

    @classmethod
    def identity(cls, method: str, scene_cut: bool = False) -> "MotionEstimate":
        return cls(
            matrix=IDENTITY_3.copy(),
            accepted=False,
            method=method,
            confidence=0.0,
            scene_cut=scene_cut,
        )


@dataclass
class FeatureCorrespondences:
    """Frame-pair point correspondences consumed by one global model fit."""

    source: np.ndarray
    destination: np.ndarray
    fb_error: float = 0.0
    classical_tracks: int = 0
    learned_tracks: int = 0
    confidence: Optional[np.ndarray] = None

    @property
    def count(self) -> int:
        return int(len(self.source))


class GridMotionEstimator:
    """Sparse global-motion estimator with quality gates and phase fallback."""

    def __init__(self, config: StabilizerConfig):
        self.config = config.motion
        self._hann: Optional[np.ndarray] = None
        self._hann_shape: Optional[Tuple[int, int]] = None
        self._persistent_points: Optional[np.ndarray] = None
        self._prior_matrix: Optional[np.ndarray] = None
        self._prior_frame_size: Tuple[int, int] = (1, 1)
        self._tracked_destination: Optional[np.ndarray] = None
        self._fit_inlier_destination: Optional[np.ndarray] = None
        self._zoom_votes = 0
        self._dense_flow = None
        self._dense_grid: Optional[np.ndarray] = None
        self._dense_grid_shape: Optional[Tuple[int, int]] = None
        if self.config.backend == "dis":
            preset = {
                "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
                "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
                "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
            }[self.config.dense_preset]
            self._dense_flow = cv2.DISOpticalFlow_create(preset)

    def reset(self) -> None:
        self._persistent_points = None
        self._prior_matrix = None
        self._tracked_destination = None
        self._fit_inlier_destination = None
        self._zoom_votes = 0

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
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return gray, scale

    def estimate(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        if previous.shape != current.shape:
            self.reset()
            return MotionEstimate.identity("resolution-change")
        if self._is_scene_cut(previous, current):
            self.reset()
            return MotionEstimate.identity("scene-cut", scene_cut=True)

        detection_start = perf_counter()
        points = self._persistent_points if self._can_reuse(previous.shape) else None
        if points is None:
            points = self._distributed_features(previous)
            detection_ms = (perf_counter() - detection_start) * 1000.0
        else:
            detection_ms = 0.0

        tracking_start = perf_counter()
        feature_estimate = self._estimate_features(
            previous,
            current,
            points,
            frame_size,
        )
        feature_estimate.feature_detection_ms = detection_ms
        feature_estimate.tracking_model_ms = (
            perf_counter() - tracking_start
        ) * 1000.0
        if feature_estimate.accepted:
            self._prior_matrix = feature_estimate.matrix.copy()
            self._prior_frame_size = frame_size
            self._persistent_points = (
                self._tracked_destination
                if self.config.persist_features else None
            )
            return feature_estimate
        self._persistent_points = None
        if self.config.prior_seeded_retry and self._prior_matrix is not None:
            retry_start = perf_counter()
            retry_points = self._distributed_features(previous)
            retry_detection_ms = (perf_counter() - retry_start) * 1000.0
            retry = self._estimate_features(previous, current, retry_points, frame_size)
            retry.feature_detection_ms += detection_ms + retry_detection_ms
            retry.feature_tracking_ms += feature_estimate.feature_tracking_ms
            retry.model_fit_ms += feature_estimate.model_fit_ms
            retry.tracking_model_ms += feature_estimate.tracking_model_ms
            if retry.accepted:
                retry.method = "prior-retry"
                self._prior_matrix = retry.matrix.copy()
                self._prior_frame_size = frame_size
                self._persistent_points = self._tracked_destination if self.config.persist_features else None
                return retry
            feature_estimate = retry
        self._prior_matrix = None
        if self.config.phase_fallback:
            phase_estimate = self._timed_phase(previous, current, frame_size)
            if phase_estimate.accepted:
                phase_estimate.tracks = feature_estimate.tracks
                phase_estimate.inliers = feature_estimate.inliers
                phase_estimate.inlier_ratio = feature_estimate.inlier_ratio
                phase_estimate.coverage = feature_estimate.coverage
                phase_estimate.reprojection_error = (
                    feature_estimate.reprojection_error
                )
                phase_estimate.fb_error = feature_estimate.fb_error
                phase_estimate.feature_detection_ms = feature_estimate.feature_detection_ms
                phase_estimate.feature_tracking_ms = (
                    feature_estimate.feature_tracking_ms
                )
                phase_estimate.model_fit_ms = feature_estimate.model_fit_ms
                phase_estimate.tracking_model_ms = (
                    feature_estimate.tracking_model_ms
                )
                phase_estimate.learned_extraction_ms = (
                    feature_estimate.learned_extraction_ms
                )
                phase_estimate.learned_matching_ms = (
                    feature_estimate.learned_matching_ms
                )
                phase_estimate.classical_tracks = (
                    feature_estimate.classical_tracks
                )
                phase_estimate.learned_tracks = feature_estimate.learned_tracks
                phase_estimate.learned_used = feature_estimate.learned_used
                return phase_estimate
            feature_estimate.phase_response = phase_estimate.phase_response
            feature_estimate.phase_ms = phase_estimate.phase_ms
        return feature_estimate

    def _can_reuse(self, shape: Tuple[int, int]) -> bool:
        points = self._persistent_points
        return bool(
            self.config.persist_features
            and points is not None
            and len(points) >= max(
                self.config.min_tracks,
                round(self.config.max_features * self.config.persistence_min_fraction),
            )
            and self._coverage(points.reshape(-1, 2), shape)
            >= self.config.persistence_min_coverage
        )

    def _timed_phase(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        """Run the fallback while keeping its cost separate from feature work."""
        start = perf_counter()
        estimate = self._estimate_phase(previous, current, frame_size)
        estimate.phase_ms = (perf_counter() - start) * 1000.0
        return estimate

    def _feature_mask(self, gray: np.ndarray) -> Optional[np.ndarray]:
        fraction = self.config.center_ignore_fraction
        bottom = self.config.bottom_ignore_fraction
        if fraction <= 0 and bottom <= 0:
            return None
        height, width = gray.shape
        mask = np.full_like(gray, 255)
        if fraction > 0:
            ignore_width = round(width * fraction)
            ignore_height = round(height * fraction)
            left = (width - ignore_width) // 2
            top = (height - ignore_height) // 2
            mask[top : top + ignore_height, left : left + ignore_width] = 0
        if bottom > 0:
            # Near ground and foreground subjects usually occupy the bottom of
            # handheld footage; detect new features only above this band.
            mask[height - round(height * bottom) :] = 0
        return mask

    def _dense_grid_points(self, gray: np.ndarray) -> np.ndarray:
        """Regular sample grid (Nx1x2 float32) for the dense-flow backend."""
        height, width = gray.shape[:2]
        if self._dense_grid is None or self._dense_grid_shape != (height, width):
            step = self.config.dense_grid_step
            ys, xs = np.mgrid[step // 2:height:step, step // 2:width:step]
            points = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
            mask = self._feature_mask(gray)
            if mask is not None:
                keep = mask[points[:, 1].astype(int), points[:, 0].astype(int)] > 0
                points = points[keep]
            self._dense_grid = points.reshape(-1, 1, 2)
            self._dense_grid_shape = (height, width)
        return self._dense_grid

    def _track_dense(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        previous_points: Optional[np.ndarray],
    ) -> tuple[Optional[FeatureCorrespondences], MotionEstimate]:
        """Correspondences from DIS dense flow sampled at the grid points."""
        if previous_points is None or len(previous_points) < self.config.min_tracks:
            estimate = MotionEstimate.identity("insufficient-features")
            estimate.tracks = 0 if previous_points is None else len(previous_points)
            return None, estimate
        flow = self._dense_flow.calc(previous, current, None)
        source = previous_points.reshape(-1, 2)
        xs = np.clip(np.rint(source[:, 0]).astype(int), 0, flow.shape[1] - 1)
        ys = np.clip(np.rint(source[:, 1]).astype(int), 0, flow.shape[0] - 1)
        destination = source + flow[ys, xs]
        finite = np.isfinite(destination).all(axis=1)
        source, destination = source[finite], destination[finite].astype(np.float32)
        tracks = int(len(source))
        return (
            FeatureCorrespondences(
                source=source,
                destination=destination,
                classical_tracks=tracks,
                confidence=np.ones(tracks, dtype=np.float32),
            ),
            MotionEstimate.identity("tracked"),
        )

    def _distributed_features(self, gray: np.ndarray) -> Optional[np.ndarray]:
        if self.config.backend == "dis":
            return self._dense_grid_points(gray)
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
        return np.asarray(selected[: cfg.max_features], dtype=np.float32).reshape(
            -1,
            1,
            2,
        )

    def _estimate_features(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        previous_points: Optional[np.ndarray],
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        tracking_start = perf_counter()
        correspondences, failure = self._track_features(
            previous,
            current,
            previous_points,
        )
        tracking_ms = (perf_counter() - tracking_start) * 1000.0
        if correspondences is None:
            self._tracked_destination = None
            failure.feature_tracking_ms = tracking_ms
            failure.tracking_model_ms = tracking_ms
            return failure

        model_start = perf_counter()
        estimate = self._fit_correspondences(
            correspondences,
            previous.shape,
            frame_size,
        )
        estimate.feature_tracking_ms = tracking_ms
        estimate.model_fit_ms = (perf_counter() - model_start) * 1000.0
        estimate.tracking_model_ms = (
            estimate.feature_tracking_ms + estimate.model_fit_ms
        )
        self._tracked_destination = (
            self._fit_inlier_destination
            if estimate.accepted else None
        )
        return estimate

    def _track_features(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        previous_points: Optional[np.ndarray],
        *,
        allow_partial: bool = False,
    ) -> tuple[Optional[FeatureCorrespondences], MotionEstimate]:
        """Track classical points without fitting a camera-motion model."""
        if self.config.backend == "dis":
            return self._track_dense(previous, current, previous_points)
        cfg = self.config
        minimum_input_tracks = 2 if allow_partial else cfg.min_tracks
        if previous_points is None or len(previous_points) < minimum_input_tracks:
            estimate = MotionEstimate.identity("insufficient-features")
            estimate.tracks = 0 if previous_points is None else len(previous_points)
            estimate.classical_tracks = estimate.tracks
            return None, estimate

        initial_points = None
        flags = 0
        if cfg.motion_prior_lk and self._prior_matrix is not None:
            small_height, small_width = previous.shape
            full_width = max(self._prior_frame_size[0], 1)
            full_height = max(self._prior_frame_size[1], 1)
            to_small = np.diag([small_width / full_width, small_height / full_height, 1.0])
            small_prior = to_small @ self._prior_matrix @ np.linalg.inv(to_small)
            initial_points = cv2.perspectiveTransform(
                previous_points.astype(np.float32), small_prior.astype(np.float32)
            )
            flags = cv2.OPTFLOW_USE_INITIAL_FLOW
        current_points, status, _ = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            previous_points,
            initial_points,
            flags=flags,
            winSize=(cfg.lk_window, cfg.lk_window),
            maxLevel=cfg.lk_levels,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                24,
                0.02,
            ),
        )
        if current_points is None or status is None:
            return None, MotionEstimate.identity("lk-failed")
        good = status.ravel().astype(bool)
        fb_mean = 0.0
        fb_errors = np.zeros(len(previous_points), dtype=np.float32)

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
                return None, MotionEstimate.identity("backward-lk-failed")
            fb_errors = np.linalg.norm(
                previous_points.reshape(-1, 2) - back_points.reshape(-1, 2),
                axis=1,
            )
            good &= back_status.ravel().astype(bool)
            good &= fb_errors <= cfg.fb_max_error
            if np.any(good):
                fb_mean = float(np.mean(fb_errors[good]))

        tracks = int(np.count_nonzero(good))
        if tracks < cfg.min_tracks and not allow_partial:
            estimate = MotionEstimate.identity("insufficient-tracks")
            estimate.tracks = tracks
            estimate.classical_tracks = tracks
            estimate.fb_error = fb_mean
            return None, estimate

        source = previous_points[good].reshape(-1, 2)
        destination = current_points[good].reshape(-1, 2)
        return (
            FeatureCorrespondences(
                source=source,
                destination=destination,
                fb_error=fb_mean,
                classical_tracks=tracks,
                confidence=np.exp(-fb_errors[good] / max(cfg.fb_max_error, 1e-6)),
            ),
            MotionEstimate.identity("tracked"),
        )

    def _fit_correspondences(
        self,
        correspondences: FeatureCorrespondences,
        estimation_shape: Tuple[int, int],
        frame_size: Tuple[int, int],
        method: str = "features",
    ) -> MotionEstimate:
        """Fit and quality-gate one global model over all feature sources."""
        cfg = self.config
        source = correspondences.source
        destination = correspondences.destination
        tracks = correspondences.count
        fb_mean = correspondences.fb_error
        if tracks < cfg.min_tracks:
            estimate = MotionEstimate.identity("insufficient-tracks")
            estimate.tracks = tracks
            estimate.classical_tracks = correspondences.classical_tracks
            estimate.learned_tracks = correspondences.learned_tracks
            estimate.fb_error = fb_mean
            return estimate

        if cfg.balanced_ransac:
            prior = None
            if self._prior_matrix is not None:
                h, w = estimation_shape
                fw, fh = self._prior_frame_size
                to_small = np.diag([w / max(fw, 1), h / max(fh, 1), 1.0])
                prior = (to_small @ self._prior_matrix @ np.linalg.inv(to_small))[:2]
            fitted = fit_balanced_similarity(
                source, destination, estimation_shape,
                rows=cfg.grid_rows, columns=cfg.grid_cols,
                threshold=cfg.ransac_threshold, iterations=cfg.ransac_iterations,
                confidence=correspondences.confidence, prior=prior,
                prior_weight=cfg.balanced_prior_weight,
            )
            small_matrix, inlier_mask = (fitted.matrix, fitted.inliers) if fitted else (None, None)
        else:
            small_matrix, inlier_mask = cv2.estimateAffinePartial2D(
                source, destination, method=cv2.RANSAC,
                ransacReprojThreshold=cfg.ransac_threshold,
                maxIters=cfg.ransac_iterations, confidence=0.995, refineIters=10,
            )
        if small_matrix is None or inlier_mask is None:
            estimate = MotionEstimate.identity("ransac-failed")
            estimate.tracks = tracks
            estimate.classical_tracks = correspondences.classical_tracks
            estimate.learned_tracks = correspondences.learned_tracks
            estimate.fb_error = fb_mean
            return estimate

        inlier_good = inlier_mask.ravel().astype(bool)
        self._fit_inlier_destination = (
            destination[inlier_good].reshape(-1, 1, 2).copy()
        )
        inliers = int(np.count_nonzero(inlier_good))
        ratio = inliers / max(tracks, 1)
        coverage = self._coverage(source[inlier_good], estimation_shape)
        predicted = cv2.transform(
            source[inlier_good].reshape(-1, 1, 2),
            small_matrix,
        ).reshape(-1, 2)
        errors = np.linalg.norm(predicted - destination[inlier_good], axis=1)
        reprojection = float(np.median(errors)) if len(errors) else float("inf")
        small_h = as_homogeneous(small_matrix)
        small_height, small_width = estimation_shape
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

        if cfg.zoom_detection:
            self._zoom_votes = self._zoom_votes + 1 if scale_change >= cfg.zoom_detection_threshold and plausible and quality_ok else 0
        fitted_matrix = full_matrix.copy()
        if not cfg.estimate_scale and not (cfg.zoom_detection and self._zoom_votes >= cfg.zoom_confirm_frames):
            params[3] = 0.0
            full_matrix = matrix_from_centered_params(params, frame_size)

        return MotionEstimate(
            matrix=full_matrix if plausible and quality_ok else IDENTITY_3.copy(),
            accepted=bool(plausible and quality_ok),
            method=method if plausible and quality_ok else f"{method}-rejected",
            confidence=confidence if plausible and quality_ok else 0.0,
            tracks=tracks,
            classical_tracks=correspondences.classical_tracks,
            learned_tracks=correspondences.learned_tracks,
            inliers=inliers,
            inlier_ratio=float(ratio),
            coverage=float(coverage),
            reprojection_error=reprojection,
            fb_error=fb_mean,
            fitted_matrix=fitted_matrix if plausible and quality_ok else None,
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

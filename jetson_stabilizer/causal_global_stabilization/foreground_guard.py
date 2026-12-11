"""Lightweight foreground-resistant motion estimation for live deployment.

The paper evaluator intentionally instantiates :class:`GridMotionEstimator`
directly.  The public API wraps it with this conservative guard so a nearby,
textured object is less likely to be mistaken for motion of the camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Optional, Tuple

import cv2
import numpy as np

from ..config import ForegroundConfig, StabilizerConfig
from .transform_geometry import IDENTITY_3, centered_params
from .feature_motion import GridMotionEstimator, MotionEstimate


# Backward-compatible name used by the first public API revision.
ForegroundGuardConfig = ForegroundConfig


@dataclass(frozen=True)
class SpatialSupport:
    """Distribution of RANSAC inliers over the configured feature grid."""

    cells: int
    rows: int
    columns: int
    maximum_cell_fraction: float


@dataclass(frozen=True)
class TileConsensus:
    """Equal-weight motion votes from independently correlated image tiles."""

    valid: int
    candidate: int
    identity: int
    candidate_corners: int
    identity_corners: int


class ForegroundGuardedEstimator(GridMotionEstimator):
    """Reject localized foreground motion while retaining global camera motion.

    Point selection is round-robin across grid cells, so every populated cell
    has equal opportunity to influence RANSAC.  If the winning model is still
    spatially localized, whole-frame phase correlation acts as an independent
    background vote.  Disagreement selects the global phase estimate; absence
    of global evidence causes safe abstention.
    """

    def __init__(
        self,
        config: StabilizerConfig,
        guard: Optional[ForegroundConfig] = None,
    ) -> None:
        super().__init__(config)
        self.guard = guard or config.foreground
        self.last_support = SpatialSupport(0, 0, 0, 1.0)
        self.last_tile_consensus = TileConsensus(0, 0, 0, 0, 0)
        self._tile_windows: dict[tuple[int, int], np.ndarray] = {}

    def _distributed_features(self, gray: np.ndarray) -> Optional[np.ndarray]:
        cfg = self.config
        if cfg.backend == "dis":
            return self._dense_grid_points(gray)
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
        buckets: list[list[np.ndarray]] = [
            [] for _ in range(cfg.grid_rows * cfg.grid_cols)
        ]
        for point in candidates.reshape(-1, 2):
            column = min(cfg.grid_cols - 1, int(point[0] * cfg.grid_cols / width))
            row = min(cfg.grid_rows - 1, int(point[1] * cfg.grid_rows / height))
            bucket = buckets[row * cfg.grid_cols + column]
            if len(bucket) < cfg.max_features_per_cell:
                bucket.append(point)

        # Interleave cells instead of flattening them in image order. With a
        # global feature limit, flattening can silently exclude the final rows.
        selected: list[np.ndarray] = []
        for rank in range(cfg.max_features_per_cell):
            for bucket in buckets:
                if rank < len(bucket):
                    selected.append(bucket[rank])
                    if len(selected) >= cfg.max_features:
                        break
            if len(selected) >= cfg.max_features:
                break
        if not selected:
            return None
        return np.asarray(selected, dtype=np.float32).reshape(-1, 1, 2)

    def _coverage(self, points: np.ndarray, shape: Tuple[int, int]) -> float:
        coverage = super()._coverage(points, shape)
        rows = self.config.grid_rows
        columns = self.config.grid_cols
        height, width = shape
        counts: dict[tuple[int, int], int] = {}
        for x, y in points:
            column = min(columns - 1, max(0, int(x * columns / width)))
            row = min(rows - 1, max(0, int(y * rows / height)))
            counts[(row, column)] = counts.get((row, column), 0) + 1
        occupied_rows = {row for row, _ in counts}
        occupied_columns = {column for _, column in counts}
        total = sum(counts.values())
        maximum_fraction = max(counts.values(), default=0) / max(total, 1)
        self.last_support = SpatialSupport(
            cells=len(counts),
            rows=len(occupied_rows),
            columns=len(occupied_columns),
            maximum_cell_fraction=float(maximum_fraction),
        )
        return coverage

    def _has_global_support(self) -> bool:
        support = self.last_support
        guard = self.guard
        return bool(
            support.cells >= guard.minimum_cells
            and support.rows >= guard.minimum_rows
            and support.columns >= guard.minimum_columns
            and support.maximum_cell_fraction <= guard.maximum_cell_fraction
        )

    def _tile_consensus(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        matrix: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> TileConsensus:
        """Compare the candidate with equal-weight local background motion."""
        height, width = previous.shape
        row_edges = np.linspace(0, height, self.config.grid_rows + 1, dtype=int)
        column_edges = np.linspace(0, width, self.config.grid_cols + 1, dtype=int)
        full_width, full_height = frame_size
        to_small = np.diag(
            [width / max(full_width, 1), height / max(full_height, 1), 1.0]
        )
        small_matrix = to_small @ matrix @ np.linalg.inv(to_small)
        valid = 0
        candidate_votes = 0
        identity_votes = 0
        candidate_corners = 0
        identity_corners = 0

        for row in range(self.config.grid_rows):
            top, bottom = row_edges[row], row_edges[row + 1]
            for column in range(self.config.grid_cols):
                left, right = column_edges[column], column_edges[column + 1]
                first = previous[top:bottom, left:right]
                second = current[top:bottom, left:right]
                if min(first.shape) < 8:
                    continue
                # Textureless cells do not provide independent motion evidence.
                if min(float(np.std(first)), float(np.std(second))) < 4.0:
                    continue
                shape = first.shape
                window = self._tile_windows.get(shape)
                if window is None:
                    window = cv2.createHanningWindow(
                        (shape[1], shape[0]),
                        cv2.CV_32F,
                    )
                    self._tile_windows[shape] = window
                shift, response = cv2.phaseCorrelate(
                    first.astype(np.float32),
                    second.astype(np.float32),
                    window,
                )
                if not np.isfinite(response) or response < self.guard.minimum_tile_response:
                    continue

                center = np.array(
                    [0.5 * (left + right), 0.5 * (top + bottom), 1.0],
                    dtype=np.float64,
                )
                predicted = small_matrix @ center
                predicted_xy = predicted[:2] / max(abs(predicted[2]), 1e-8)
                displacement = predicted_xy - center[:2]
                measured = np.asarray(shift, dtype=np.float64)
                valid += 1
                supports_candidate = bool(
                    np.linalg.norm(measured - displacement)
                    <= self.guard.tile_model_error_px
                )
                supports_identity = bool(
                    np.linalg.norm(measured) <= self.guard.tile_identity_motion_px
                )
                candidate_votes += int(supports_candidate)
                identity_votes += int(supports_identity)
                is_corner = row in {0, self.config.grid_rows - 1} and column in {
                    0,
                    self.config.grid_cols - 1,
                }
                if is_corner:
                    candidate_corners += int(supports_candidate)
                    identity_corners += int(supports_identity)

        return TileConsensus(
            valid,
            candidate_votes,
            identity_votes,
            candidate_corners,
            identity_corners,
        )

    @staticmethod
    def _copy_feature_telemetry(
        destination: MotionEstimate,
        source: MotionEstimate,
    ) -> MotionEstimate:
        destination.tracks = source.tracks
        destination.inliers = source.inliers
        destination.inlier_ratio = source.inlier_ratio
        destination.coverage = source.coverage
        destination.reprojection_error = source.reprojection_error
        destination.fb_error = source.fb_error
        destination.feature_detection_ms = source.feature_detection_ms
        destination.feature_tracking_ms = source.feature_tracking_ms
        destination.model_fit_ms = source.model_fit_ms
        destination.tracking_model_ms = source.tracking_model_ms
        destination.phase_ms += source.phase_ms
        destination.learned_extraction_ms = source.learned_extraction_ms
        destination.learned_matching_ms = source.learned_matching_ms
        destination.classical_tracks = source.classical_tracks
        destination.learned_tracks = source.learned_tracks
        destination.learned_used = source.learned_used
        return destination

    def _reject_foreground(
        self,
        source: MotionEstimate,
        method: str,
        phase_response: float,
    ) -> MotionEstimate:
        hold_path = self.guard.rejection_mode != "reset" or (
            method == "foreground-ambiguous" and self.guard.hold_ambiguous_motion
        )
        rejected = self._copy_feature_telemetry(
            MotionEstimate.identity(method, scene_cut=not hold_path),
            source,
        )
        rejected.phase_response = phase_response
        rejected.matrix = IDENTITY_3.copy()
        return rejected

    def estimate(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        frame_size: Tuple[int, int],
    ) -> MotionEstimate:
        self.last_support = SpatialSupport(0, 0, 0, 1.0)
        self.last_tile_consensus = TileConsensus(0, 0, 0, 0, 0)
        estimate = super().estimate(previous, current, frame_size)
        if not self.guard.guard_decisions:
            return estimate
        if not estimate.accepted or estimate.method not in {"features", "hybrid", "prior-retry"}:
            return estimate

        params = centered_params(estimate.matrix, frame_size)
        diagonal = hypot(*frame_size)
        feature_motion = float(
            np.linalg.norm(params[:2]) + abs(params[2]) * 0.5 * diagonal
        )
        if feature_motion < self.guard.minimum_guarded_motion_px:
            return estimate

        model = estimate.matrix
        if self.guard.consensus_model == "fitted" and estimate.fitted_matrix is not None:
            model = estimate.fitted_matrix
        consensus = self._tile_consensus(
            previous,
            current,
            model,
            frame_size,
        )
        self.last_tile_consensus = consensus
        enough_tiles = consensus.valid >= self.guard.minimum_tile_votes
        if (
            enough_tiles
            and consensus.identity_corners >= 2
            and consensus.identity_corners > consensus.candidate_corners
        ):
            return self._reject_foreground(
                estimate,
                "foreground-static-background",
                0.0,
            )
        if (
            enough_tiles
            and consensus.identity >= self.guard.minimum_tile_votes
            and consensus.identity >= consensus.candidate + self.guard.tile_vote_margin
        ):
            return self._reject_foreground(
                estimate,
                "foreground-static-background",
                0.0,
            )
        if (
            enough_tiles
            and consensus.candidate >= self.guard.minimum_tile_votes
            and consensus.candidate >= consensus.identity + self.guard.tile_vote_margin
            and consensus.candidate_corners >= 2
        ):
            return estimate

        if (
            self.guard.strong_consensus_bypass_enabled
            and estimate.inlier_ratio >= self.guard.strong_consensus_ratio
            and estimate.coverage >= self.guard.strong_consensus_coverage
            and estimate.reprojection_error <= self.guard.strong_consensus_max_error
            and self._has_global_support()
            and not (
                enough_tiles
                and consensus.identity >= self.guard.minimum_tile_votes
            )
        ):
            return estimate

        phase = self._timed_phase(previous, current, frame_size)
        if phase.accepted:
            phase_params = centered_params(phase.matrix, frame_size)
            disagreement = float(
                np.linalg.norm(params[:2] - phase_params[:2])
                + abs(params[2] - phase_params[2]) * 0.5 * diagonal
            )
            if disagreement < self.guard.phase_disagreement_px:
                if self._has_global_support() and consensus.candidate_corners >= 2:
                    return estimate
                # Agreement from one localized textured region is ambiguous:
                # phase correlation may be locking onto the same foreground.
                return self._reject_foreground(
                    estimate,
                    "foreground-ambiguous",
                    phase.phase_response,
                )
            phase.method = "foreground-phase"
            return self._copy_feature_telemetry(phase, estimate)

        estimate.phase_ms += phase.phase_ms
        return self._reject_foreground(
            estimate,
            "foreground-rejected",
            phase.phase_response,
        )

"""Sparse optical-flow tracker for propagating an initialized object mask."""

from dataclasses import dataclass

import cv2
import numpy as np

from utils.mask_geometry import bbox_area, clamp_bbox, mask_to_bbox


@dataclass(frozen=True)
class OpticalFlowTrackResult:
    """One propagated mask from sparse optical-flow point tracking."""

    mask: np.ndarray
    bbox: list[int]
    confidence: float
    tracked_points: int
    total_points: int
    inlier_ratio: float
    dx: float
    dy: float
    transform_model: str

    def as_debug(self):
        return {
            "confidence": round(float(self.confidence), 4),
            "tracked_points": int(self.tracked_points),
            "total_points": int(self.total_points),
            "inlier_ratio": round(float(self.inlier_ratio), 4),
            "dx": round(float(self.dx), 3),
            "dy": round(float(self.dy), 3),
            "transform_model": self.transform_model,
        }


class OpticalFlowTracker:
    """Track one initialized mask with sparse Lucas-Kanade optical flow."""

    def __init__(
        self,
        enabled=True,
        resize_width=320,
        min_mask_pixels=48,
        min_confidence=0.45,
        tracking_only=False,
        max_points=900,
        grid_step=6,
        min_tracked_points=24,
        max_lk_error=18.0,
        forward_backward_max_error=1.5,
        interior_erode_ratio=0.03,
        transform_model="homography",
        homography_min_points=16,
        homography_min_inlier_ratio=0.45,
        min_area_ratio=0.25,
        max_area_ratio=1.35,
        max_bbox_area_ratio=1.5,
        kalman_enabled=True,
        kalman_process_noise=0.03,
        kalman_measurement_noise=0.2,
        segmentation_check_interval=15,
        refresh_on_low_confidence=False,
        refresh_confidence_threshold=0.6,
        refresh_cooldown_frames=10,
        refresh_on_scale_change=True,
        scale_change_min_ratio=0.55,
        scale_change_max_ratio=1.8,
        refresh_on_trusted_overlap_drop=True,
        trusted_overlap_min_mask_iou=0.02,
        trusted_overlap_min_bbox_iou=0.05,
        segmentation_check_min_mask_iou=0.25,
        segmentation_check_min_bbox_iou=0.35,
        segmentation_check_min_trusted_mask_iou=0.06,
        segmentation_check_min_trusted_bbox_iou=0.12,
        segmentation_check_large_candidate_frame_ratio=0.55,
        segmentation_check_large_candidate_min_trusted_coverage=0.35,
        segmentation_check_search_proposed_bbox=False,
        reset_on_rejected_segmentation_refresh=True,
        forced_refresh_min_trusted_coverage=0.55,
        forced_refresh_min_trusted_mask_iou=0.12,
        forced_refresh_min_trusted_bbox_iou=0.22,
        ):
        self.enabled = bool(enabled)
        self.tracking_only = bool(tracking_only)
        self.resize_width = max(64, int(resize_width))
        self.min_mask_pixels = max(1, int(min_mask_pixels))
        self.min_confidence = float(min_confidence)
        self.max_points = max(8, int(max_points))
        self.grid_step = max(2, int(grid_step))
        self.min_tracked_points = max(4, int(min_tracked_points))
        self.max_lk_error = max(0.0, float(max_lk_error))
        self.forward_backward_max_error = max(0.0, float(forward_backward_max_error))
        self.interior_erode_ratio = max(0.0, float(interior_erode_ratio))
        self.transform_model = str(transform_model).strip().lower()
        if self.transform_model not in {"translation", "affine", "homography", "adaptive"}:
            self.transform_model = "homography"
        self.homography_min_points = max(4, int(homography_min_points))
        self.homography_min_inlier_ratio = max(0.0, min(float(homography_min_inlier_ratio), 1.0))
        self.min_area_ratio = max(0.01, float(min_area_ratio))
        self.max_area_ratio = max(self.min_area_ratio, float(max_area_ratio))
        self.max_bbox_area_ratio = max(1.0, float(max_bbox_area_ratio))
        self.kalman_enabled = bool(kalman_enabled)
        self.kalman_process_noise = max(1e-6, float(kalman_process_noise))
        self.kalman_measurement_noise = max(1e-6, float(kalman_measurement_noise))
        self.segmentation_check_interval = max(0, int(segmentation_check_interval))
        self.refresh_on_low_confidence = bool(refresh_on_low_confidence)
        self.refresh_confidence_threshold = float(refresh_confidence_threshold)
        self.refresh_cooldown_frames = max(0, int(refresh_cooldown_frames))
        self.refresh_on_scale_change = bool(refresh_on_scale_change)
        self.scale_change_min_ratio = max(0.0, float(scale_change_min_ratio))
        self.scale_change_max_ratio = max(self.scale_change_min_ratio, float(scale_change_max_ratio))
        self.refresh_on_trusted_overlap_drop = bool(refresh_on_trusted_overlap_drop)
        self.trusted_overlap_min_mask_iou = max(0.0, float(trusted_overlap_min_mask_iou))
        self.trusted_overlap_min_bbox_iou = max(0.0, float(trusted_overlap_min_bbox_iou))
        self.segmentation_check_min_mask_iou = float(segmentation_check_min_mask_iou)
        self.segmentation_check_min_bbox_iou = float(segmentation_check_min_bbox_iou)
        self.segmentation_check_min_trusted_mask_iou = float(segmentation_check_min_trusted_mask_iou)
        self.segmentation_check_min_trusted_bbox_iou = float(segmentation_check_min_trusted_bbox_iou)
        self.segmentation_check_large_candidate_frame_ratio = max(
            0.0,
            float(segmentation_check_large_candidate_frame_ratio),
        )
        self.segmentation_check_large_candidate_min_trusted_coverage = max(
            0.0,
            float(segmentation_check_large_candidate_min_trusted_coverage),
        )
        self.segmentation_check_search_proposed_bbox = bool(segmentation_check_search_proposed_bbox)
        self.reset_on_rejected_segmentation_refresh = bool(reset_on_rejected_segmentation_refresh)
        self.forced_refresh_min_trusted_coverage = max(0.0, float(forced_refresh_min_trusted_coverage))
        self.forced_refresh_min_trusted_mask_iou = max(0.0, float(forced_refresh_min_trusted_mask_iou))
        self.forced_refresh_min_trusted_bbox_iou = max(0.0, float(forced_refresh_min_trusted_bbox_iou))
        self._tracking_gray = None
        self._tracking_mask = None
        self._tracking_points = None
        self._tracking_scale = 1.0
        self._kalman = None

    @classmethod
    def from_config(cls, config):
        config = config or {}
        return cls(
            enabled=config.get("enabled", True),
            resize_width=config.get("resize_width", 320),
            min_mask_pixels=config.get("min_mask_pixels", 48),
            min_confidence=config.get("min_confidence", 0.45),
            tracking_only=config.get("tracking_only", False),
            max_points=config.get("max_points", 900),
            grid_step=config.get("grid_step", 6),
            min_tracked_points=config.get("min_tracked_points", 24),
            max_lk_error=config.get("max_lk_error", 18.0),
            forward_backward_max_error=config.get("forward_backward_max_error", 1.5),
            interior_erode_ratio=config.get("interior_erode_ratio", 0.03),
            transform_model=config.get("transform_model", "homography"),
            homography_min_points=config.get("homography_min_points", 16),
            homography_min_inlier_ratio=config.get("homography_min_inlier_ratio", 0.45),
            min_area_ratio=config.get("min_area_ratio", 0.25),
            max_area_ratio=config.get("max_area_ratio", 1.35),
            max_bbox_area_ratio=config.get("max_bbox_area_ratio", 1.5),
            kalman_enabled=config.get("kalman_enabled", True),
            kalman_process_noise=config.get("kalman_process_noise", 0.03),
            kalman_measurement_noise=config.get("kalman_measurement_noise", 0.2),
            segmentation_check_interval=config.get("segmentation_check_interval", 15),
            refresh_on_low_confidence=config.get("refresh_on_low_confidence", False),
            refresh_confidence_threshold=config.get("refresh_confidence_threshold", 0.6),
            refresh_cooldown_frames=config.get("refresh_cooldown_frames", 10),
            refresh_on_scale_change=config.get("refresh_on_scale_change", True),
            scale_change_min_ratio=config.get("scale_change_min_ratio", 0.55),
            scale_change_max_ratio=config.get("scale_change_max_ratio", 1.8),
            refresh_on_trusted_overlap_drop=config.get("refresh_on_trusted_overlap_drop", True),
            trusted_overlap_min_mask_iou=config.get("trusted_overlap_min_mask_iou", 0.02),
            trusted_overlap_min_bbox_iou=config.get("trusted_overlap_min_bbox_iou", 0.05),
            segmentation_check_min_mask_iou=config.get("segmentation_check_min_mask_iou", 0.25),
            segmentation_check_min_bbox_iou=config.get("segmentation_check_min_bbox_iou", 0.35),
            segmentation_check_min_trusted_mask_iou=config.get("segmentation_check_min_trusted_mask_iou", 0.06),
            segmentation_check_min_trusted_bbox_iou=config.get("segmentation_check_min_trusted_bbox_iou", 0.12),
            segmentation_check_large_candidate_frame_ratio=config.get(
                "segmentation_check_large_candidate_frame_ratio",
                0.55,
            ),
            segmentation_check_large_candidate_min_trusted_coverage=config.get(
                "segmentation_check_large_candidate_min_trusted_coverage",
                0.35,
            ),
            segmentation_check_search_proposed_bbox=config.get("segmentation_check_search_proposed_bbox", False),
            reset_on_rejected_segmentation_refresh=config.get("reset_on_rejected_segmentation_refresh", True),
            forced_refresh_min_trusted_coverage=config.get("forced_refresh_min_trusted_coverage", 0.55),
            forced_refresh_min_trusted_mask_iou=config.get("forced_refresh_min_trusted_mask_iou", 0.12),
            forced_refresh_min_trusted_bbox_iou=config.get("forced_refresh_min_trusted_bbox_iou", 0.22),
        )

    def reset(self):
        self._tracking_gray = None
        self._tracking_mask = None
        self._tracking_points = None
        self._tracking_scale = 1.0
        self._kalman = None

    def runtime_status(self):
        return {
            "enabled": self.enabled,
            "tracking_only": self.tracking_only,
            "resize_width": self.resize_width,
            "min_confidence": self.min_confidence,
            "max_points": self.max_points,
            "grid_step": self.grid_step,
            "min_tracked_points": self.min_tracked_points,
            "max_lk_error": self.max_lk_error,
            "forward_backward_max_error": self.forward_backward_max_error,
            "interior_erode_ratio": self.interior_erode_ratio,
            "transform_model": self.transform_model,
            "homography_min_points": self.homography_min_points,
            "homography_min_inlier_ratio": self.homography_min_inlier_ratio,
            "min_area_ratio": self.min_area_ratio,
            "max_area_ratio": self.max_area_ratio,
            "max_bbox_area_ratio": self.max_bbox_area_ratio,
            "kalman_enabled": self.kalman_enabled,
            "kalman_process_noise": self.kalman_process_noise,
            "kalman_measurement_noise": self.kalman_measurement_noise,
            "segmentation_check_interval": self.segmentation_check_interval,
            "refresh_on_low_confidence": self.refresh_on_low_confidence,
            "refresh_confidence_threshold": self.refresh_confidence_threshold,
            "refresh_cooldown_frames": self.refresh_cooldown_frames,
            "refresh_on_scale_change": self.refresh_on_scale_change,
            "scale_change_min_ratio": self.scale_change_min_ratio,
            "scale_change_max_ratio": self.scale_change_max_ratio,
            "refresh_on_trusted_overlap_drop": self.refresh_on_trusted_overlap_drop,
            "trusted_overlap_min_mask_iou": self.trusted_overlap_min_mask_iou,
            "trusted_overlap_min_bbox_iou": self.trusted_overlap_min_bbox_iou,
            "segmentation_check_min_mask_iou": self.segmentation_check_min_mask_iou,
            "segmentation_check_min_bbox_iou": self.segmentation_check_min_bbox_iou,
            "segmentation_check_min_trusted_mask_iou": self.segmentation_check_min_trusted_mask_iou,
            "segmentation_check_min_trusted_bbox_iou": self.segmentation_check_min_trusted_bbox_iou,
            "segmentation_check_large_candidate_frame_ratio": self.segmentation_check_large_candidate_frame_ratio,
            "segmentation_check_large_candidate_min_trusted_coverage": (
                self.segmentation_check_large_candidate_min_trusted_coverage
            ),
            "segmentation_check_search_proposed_bbox": self.segmentation_check_search_proposed_bbox,
            "reset_on_rejected_segmentation_refresh": self.reset_on_rejected_segmentation_refresh,
            "forced_refresh_min_trusted_coverage": self.forced_refresh_min_trusted_coverage,
            "forced_refresh_min_trusted_mask_iou": self.forced_refresh_min_trusted_mask_iou,
            "forced_refresh_min_trusted_bbox_iou": self.forced_refresh_min_trusted_bbox_iou,
        }

    def initialize_tracking(self, frame, mask):
        if not self.enabled or frame is None or mask is None:
            return False
        gray, scale = self._prepare_gray(frame)
        tracking_mask = self._resize_mask(mask, gray.shape).astype(np.uint8)
        points = self._sample_mask_points(gray, tracking_mask)
        if points is None or len(points) < self.min_tracked_points:
            return False
        self._tracking_gray = gray
        self._tracking_mask = tracking_mask
        self._tracking_points = points
        self._tracking_scale = scale
        self._initialize_kalman(mask_to_bbox(tracking_mask))
        return True

    def track_mask(self, frame):
        if (
            not self.enabled
            or frame is None
            or self._tracking_gray is None
            or self._tracking_mask is None
            or self._tracking_points is None
        ):
            return None

        current_gray, current_scale = self._prepare_gray(frame)
        if current_gray.shape != self._tracking_gray.shape:
            return None

        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            self._tracking_gray,
            current_gray,
            self._tracking_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if next_points is None or status is None:
            return None

        previous_points, current_points, quality_ratio = self._filter_tracked_points(
            self._tracking_gray,
            current_gray,
            self._tracking_points,
            next_points,
            status,
            error,
        )
        tracked_count = len(current_points)
        total_count = len(self._tracking_points)
        if tracked_count < self.min_tracked_points:
            return None

        previous_area = max(1.0, float(np.count_nonzero(self._tracking_mask)))
        previous_bbox = mask_to_bbox(self._tracking_mask)
        previous_bbox_area = 1.0 if previous_bbox is None else max(1.0, float(bbox_area(previous_bbox)))
        warped_mask, matrix, inlier_ratio, transform_model = self._warp_tracking_mask(
            previous_points,
            current_points,
            current_gray.shape,
            previous_area,
            previous_bbox_area,
        )
        if warped_mask is None:
            return None

        full_mask = cv2.resize(
            warped_mask.astype(np.uint8),
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        bbox = mask_to_bbox(full_mask)
        if bbox is None:
            return None
        bbox = self._correct_bbox_with_kalman(bbox, frame.shape)

        kept_points = current_points
        if len(kept_points) > self.max_points:
            kept_points = kept_points[: self.max_points]
        self._tracking_gray = current_gray
        self._tracking_mask = warped_mask.astype(np.uint8)
        self._tracking_points = self._refresh_points(current_gray, self._tracking_mask, kept_points)
        self._tracking_scale = current_scale

        scale_back = 1.0 / max(current_scale, 1e-6)
        point_support = min(1.0, float(tracked_count) / max(1.0, float(self.min_tracked_points)))
        quality_support = min(1.0, max(0.2, quality_ratio * 2.0))
        confidence = float(np.clip(point_support * inlier_ratio * quality_support, 0.0, 1.0))
        return OpticalFlowTrackResult(
            mask=full_mask,
            bbox=bbox,
            confidence=confidence,
            tracked_points=tracked_count,
            total_points=total_count,
            inlier_ratio=inlier_ratio,
            dx=float(matrix[0, 2] * scale_back),
            dy=float(matrix[1, 2] * scale_back),
            transform_model=transform_model,
        )

    def _filter_tracked_points(self, previous_gray, current_gray, previous_points, next_points, status, error):
        tracked = status.reshape(-1) > 0
        if error is not None and self.max_lk_error > 0.0:
            tracked &= error.reshape(-1) <= self.max_lk_error

        previous_flat = previous_points.reshape(-1, 2)
        current_flat = next_points.reshape(-1, 2)
        previous_kept = previous_flat[tracked]
        current_kept = current_flat[tracked]
        if len(current_kept) == 0:
            return previous_kept, current_kept, 0.0

        if self.forward_backward_max_error > 0.0:
            backward_points, backward_status, _backward_error = cv2.calcOpticalFlowPyrLK(
                current_gray,
                previous_gray,
                current_kept.reshape(-1, 1, 2),
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if backward_points is None or backward_status is None:
                return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), 0.0
            fb_error = np.linalg.norm(backward_points.reshape(-1, 2) - previous_kept, axis=1)
            consistent = (backward_status.reshape(-1) > 0) & (fb_error <= self.forward_backward_max_error)
            previous_kept = previous_kept[consistent]
            current_kept = current_kept[consistent]

        quality_ratio = float(len(current_kept)) / max(1.0, float(len(previous_points)))
        return previous_kept.astype(np.float32), current_kept.astype(np.float32), quality_ratio

    def _warp_tracking_mask(self, previous_points, current_points, target_shape, previous_area, previous_bbox_area):
        if self.transform_model in {"homography", "adaptive"} and len(current_points) >= self.homography_min_points:
            warped_mask, matrix, inlier_ratio = self._try_homography_warp(
                previous_points,
                current_points,
                target_shape,
            )
            if (
                inlier_ratio >= self.homography_min_inlier_ratio
                and self._valid_warped_mask(warped_mask, previous_area, previous_bbox_area)
            ):
                return warped_mask, matrix, inlier_ratio, "homography"
            if self.transform_model == "homography":
                return None, None, 0.0, "none"
        if self.transform_model in {"affine", "homography", "adaptive"} and len(current_points) >= 6:
            warped_mask, matrix, inlier_ratio = self._try_affine_warp(
                previous_points,
                current_points,
                target_shape,
            )
            if self._valid_warped_mask(warped_mask, previous_area, previous_bbox_area):
                return warped_mask, matrix, inlier_ratio, "affine"
        warped_mask, matrix, inlier_ratio, transform_model = self._translation_warp(
            previous_points,
            current_points,
            target_shape,
        )
        if not self._valid_warped_mask(warped_mask, previous_area, previous_bbox_area):
            return None, None, 0.0, "none"
        return warped_mask, matrix, inlier_ratio, transform_model

    def _valid_warped_mask(self, warped_mask, previous_area, previous_bbox_area):
        if warped_mask is None:
            return False
        warped_area = float(np.count_nonzero(warped_mask))
        if warped_area < self.min_mask_pixels:
            return False
        area_ratio = warped_area / max(1.0, float(previous_area))
        if area_ratio < self.min_area_ratio or area_ratio > self.max_area_ratio:
            return False
        warped_bbox = mask_to_bbox(warped_mask)
        if warped_bbox is None:
            return False
        bbox_ratio = float(bbox_area(warped_bbox)) / max(1.0, float(previous_bbox_area))
        return bbox_ratio <= self.max_bbox_area_ratio

    def _initialize_kalman(self, bbox):
        if not self.kalman_enabled or bbox is None:
            self._kalman = None
            return
        x1, y1, x2, y2 = bbox
        cx = 0.5 * float(x1 + x2)
        cy = 0.5 * float(y1 + y2)
        width = max(1.0, float(x2 - x1))
        height = max(1.0, float(y2 - y1))
        kalman = cv2.KalmanFilter(8, 4)
        kalman.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        kalman.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        kalman.processNoiseCov = np.eye(8, dtype=np.float32) * self.kalman_process_noise
        kalman.measurementNoiseCov = np.eye(4, dtype=np.float32) * self.kalman_measurement_noise
        kalman.errorCovPost = np.eye(8, dtype=np.float32)
        kalman.statePost = np.array([[cx], [cy], [width], [height], [0], [0], [0], [0]], dtype=np.float32)
        self._kalman = kalman

    def _correct_bbox_with_kalman(self, bbox, frame_shape):
        if not self.kalman_enabled:
            return bbox
        if self._kalman is None:
            self._initialize_kalman(bbox)
            return bbox
        x1, y1, x2, y2 = bbox
        measurement = np.array(
            [
                [0.5 * float(x1 + x2)],
                [0.5 * float(y1 + y2)],
                [max(1.0, float(x2 - x1))],
                [max(1.0, float(y2 - y1))],
            ],
            dtype=np.float32,
        )
        self._kalman.predict()
        corrected = self._kalman.correct(measurement)
        cx, cy, width, height = (float(corrected[index, 0]) for index in range(4))
        width = max(1.0, width)
        height = max(1.0, height)
        return clamp_bbox(
            [
                int(round(cx - (0.5 * width))),
                int(round(cy - (0.5 * height))),
                int(round(cx + (0.5 * width))),
                int(round(cy + (0.5 * height))),
            ],
            frame_shape,
        )

    def _try_homography_warp(self, previous_points, current_points, target_shape):
        matrix, inliers = cv2.findHomography(
            previous_points,
            current_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=300,
            confidence=0.98,
        )
        if matrix is None or not np.isfinite(matrix).all():
            return None, None, 0.0
        matrix = matrix.astype(np.float32)
        warped_mask = cv2.warpPerspective(
            self._tracking_mask,
            matrix,
            (target_shape[1], target_shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        inlier_ratio = self._inlier_ratio(inliers)
        return warped_mask, matrix[:2, :], inlier_ratio

    def _try_affine_warp(self, previous_points, current_points, target_shape):
        matrix, inliers = cv2.estimateAffinePartial2D(
            previous_points,
            current_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=200,
            confidence=0.98,
            refineIters=5,
        )
        if matrix is None or not np.isfinite(matrix).all():
            return None, None, 0.0
        matrix = matrix.astype(np.float32)
        warped_mask = cv2.warpAffine(
            self._tracking_mask,
            matrix,
            (target_shape[1], target_shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return warped_mask, matrix, self._inlier_ratio(inliers)

    def _translation_warp(self, previous_points, current_points, target_shape):
        delta = np.median(current_points - previous_points, axis=0)
        matrix = np.array([[1.0, 0.0, delta[0]], [0.0, 1.0, delta[1]]], dtype=np.float32)
        warped_mask = cv2.warpAffine(
            self._tracking_mask,
            matrix,
            (target_shape[1], target_shape[0]),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return warped_mask, matrix, 1.0, "translation"

    @staticmethod
    def _inlier_ratio(inliers):
        if inliers is None:
            return 1.0
        return float(np.count_nonzero(inliers)) / max(1.0, float(len(inliers)))

    def _sample_mask_points(self, gray, mask):
        feature_mask = self._interior_mask(mask)
        features = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_points,
            qualityLevel=0.01,
            minDistance=max(2, self.grid_step // 2),
            mask=feature_mask,
            blockSize=3,
        )
        sampled = []
        if features is not None:
            sampled.extend(features.reshape(-1, 2).tolist())

        ys, xs = np.nonzero(feature_mask)
        if len(xs) == 0:
            ys, xs = np.nonzero(mask)
        if len(xs) > 0:
            step = max(1, self.grid_step)
            grid = np.column_stack((xs[::step], ys[::step])).astype(np.float32)
            sampled.extend(grid.tolist())

        if not sampled:
            return None
        points = np.asarray(sampled, dtype=np.float32)
        if len(points) > self.max_points:
            indices = np.linspace(0, len(points) - 1, self.max_points).astype(np.int32)
            points = points[indices]
        return points.reshape(-1, 1, 2)

    def _interior_mask(self, mask):
        mask_u8 = mask.astype(np.uint8)
        if self.interior_erode_ratio <= 0.0:
            return mask_u8
        bbox = mask_to_bbox(mask_u8)
        if bbox is None:
            return mask_u8
        width = max(1, int(bbox[2] - bbox[0]))
        height = max(1, int(bbox[3] - bbox[1]))
        radius = int(round(min(width, height) * self.interior_erode_ratio))
        if radius <= 0:
            return mask_u8
        kernel_size = max(3, (2 * radius) + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(mask_u8, kernel, iterations=1)
        if np.count_nonzero(eroded) < self.min_mask_pixels:
            return mask_u8
        return eroded

    def _refresh_points(self, gray, mask, carried_points):
        points = carried_points.reshape(-1, 2) if carried_points is not None and len(carried_points) > 0 else None
        if points is None or len(points) < self.min_tracked_points:
            return self._sample_mask_points(gray, mask)

        inside = []
        height, width = mask.shape[:2]
        for x, y in points:
            ix, iy = int(round(x)), int(round(y))
            if 0 <= ix < width and 0 <= iy < height and mask[iy, ix] > 0:
                inside.append([x, y])
        points = np.asarray(inside, dtype=np.float32) if inside else np.empty((0, 2), dtype=np.float32)
        if len(points) < self.min_tracked_points or len(points) < (0.5 * self.max_points):
            fresh = self._sample_mask_points(gray, mask)
            if fresh is not None:
                fresh = fresh.reshape(-1, 2)
                points = fresh if len(points) == 0 else np.vstack((points, fresh))
        if len(points) > self.max_points:
            points = points[: self.max_points]
        return points.reshape(-1, 1, 2)

    def _prepare_gray(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, float(self.resize_width) / max(1.0, float(width)))
        if scale < 1.0:
            frame = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return gray, scale

    @staticmethod
    def _resize_mask(mask, target_shape):
        resized = cv2.resize(mask.astype(np.uint8), (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
        return resized > 0

"""Runtime camera dewarping class."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from camera_tools.calibration_io import load_calibration
from utils.image_utils import ensure_bgr_uint8


class CameraDewarper:
    """Dewarp frames using saved camera calibration parameters."""

    def __init__(self, camera_type: str, calibration_dir: Path | str | None = None):
        self.calibration_dir = calibration_dir
        self.camera_type = None
        self.camera_matrix = None
        self.dist_coefficients = None
        self.calibration_image_size = None
        self._map_cache = {}
        self.update_camera_type(camera_type)

    def update_camera_type(self, camera_type: str) -> None:
        """Switch this dewarper to another saved camera calibration."""
        calibration = load_calibration(camera_type, calibration_dir=self.calibration_dir)
        self.camera_type = camera_type
        self.camera_matrix = calibration["camera_matrix"]
        self.dist_coefficients = calibration["dist_coefficients"]
        self.calibration_image_size = tuple(calibration.get("image_size", ()))
        self._map_cache.clear()

    def dewarp(self, frame, crop_to_valid_region: bool = False):
        """Return an undistorted copy of a BGR frame."""
        frame = ensure_bgr_uint8(frame)
        height, width = frame.shape[:2]
        map_x, map_y, roi = self._maps_for_size(width, height)
        dewarped = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
        if not crop_to_valid_region:
            return dewarped

        x, y, roi_width, roi_height = roi
        if roi_width <= 0 or roi_height <= 0:
            return dewarped
        return dewarped[y : y + roi_height, x : x + roi_width]

    def _maps_for_size(self, width: int, height: int):
        cache_key = (width, height)
        if cache_key not in self._map_cache:
            camera_matrix = self._matrix_for_size(width, height)
            new_matrix, roi = cv2.getOptimalNewCameraMatrix(
                camera_matrix,
                self.dist_coefficients,
                (width, height),
                1,
                (width, height),
            )
            map_x, map_y = cv2.initUndistortRectifyMap(
                camera_matrix,
                self.dist_coefficients,
                None,
                new_matrix,
                (width, height),
                cv2.CV_16SC2,
            )
            self._map_cache[cache_key] = (map_x, map_y, roi)
        return self._map_cache[cache_key]

    def _matrix_for_size(self, width: int, height: int):
        if not self.calibration_image_size or len(self.calibration_image_size) != 2:
            return self.camera_matrix

        calibration_width, calibration_height = self.calibration_image_size
        if calibration_width == width and calibration_height == height:
            return self.camera_matrix

        scaled = np.array(self.camera_matrix, dtype=np.float64, copy=True)
        scaled[0, 0] *= width / calibration_width
        scaled[0, 2] *= width / calibration_width
        scaled[1, 1] *= height / calibration_height
        scaled[1, 2] *= height / calibration_height
        return scaled

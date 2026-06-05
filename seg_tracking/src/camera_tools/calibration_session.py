"""Interactive camera calibration capture and solve logic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import threading
import time

import cv2
import numpy as np

from ui.video_io import LatestFrameReader, open_video, read_capture_frame, should_use_latest_frame_reader
from utils.image_utils import ensure_bgr_uint8
from utils.opencv_env import configure_opencv_qt_fonts


@dataclass(frozen=True)
class CalibrationGrid:
    """Chessboard calibration grid definition."""

    columns: int = 9
    rows: int = 6
    square_size: float = 1.0

    @property
    def pattern_size(self) -> tuple[int, int]:
        return self.columns, self.rows

    def object_points(self):
        """Return one grid's object-space points for this orientation."""
        points = np.zeros((self.rows * self.columns, 3), np.float32)
        points[:, :2] = np.mgrid[0 : self.columns, 0 : self.rows].T.reshape(-1, 2)
        points *= self.square_size
        return points

    def swapped(self):
        """Return the same grid with row/column counts swapped."""
        return CalibrationGrid(columns=self.rows, rows=self.columns, square_size=self.square_size)


class CalibrationRecorder:
    """Capture calibration board observations from a live video source."""

    def __init__(
        self,
        source=0,
        grid: CalibrationGrid | None = None,
        window_name: str = "Camera Calibration",
        min_samples: int = 5,
        try_swapped_grid: bool = True,
        preview_detection: bool = True,
        detection_interval_sec: float = 0.25,
        sample_interval_sec: float = 0.35,
        use_sb_detector: bool = True,
        sb_exhaustive: bool = False,
        auto_detect_roi_scale: float = 0.7,
        auto_detect_min_columns: int = 4,
        auto_detect_max_columns: int = 16,
        auto_detect_min_rows: int = 4,
        auto_detect_max_rows: int = 12,
    ):
        self.source = source
        self.grid = grid or CalibrationGrid()
        self.window_name = window_name
        self.min_samples = max(1, int(min_samples))
        self.try_swapped_grid = try_swapped_grid
        self.preview_detection = preview_detection
        self.detection_interval_sec = max(0.0, float(detection_interval_sec))
        self.sample_interval_sec = max(0.0, float(sample_interval_sec))
        self.use_sb_detector = use_sb_detector
        self.sb_exhaustive = sb_exhaustive
        self.auto_detect_roi_scale = min(max(float(auto_detect_roi_scale), 0.1), 1.0)
        self.auto_detect_min_columns = max(2, int(auto_detect_min_columns))
        self.auto_detect_max_columns = max(self.auto_detect_min_columns, int(auto_detect_max_columns))
        self.auto_detect_min_rows = max(2, int(auto_detect_min_rows))
        self.auto_detect_max_rows = max(self.auto_detect_min_rows, int(auto_detect_max_rows))
        self._auto_detect_message = ""
        self._auto_detect_message_until = 0.0

    def collect_points(self) -> tuple[list[np.ndarray], list[np.ndarray], tuple[int, int], CalibrationGrid]:
        """Open the stream and collect chessboard corners between space presses."""
        configure_opencv_qt_fonts()
        resolved_source, frame_source = self._open_frame_source()

        object_points = []
        image_points = []
        recording = False
        grid_locked = False
        image_size = None
        detected_grid = self.grid
        grid_found = False
        last_corners = None
        detection_seq = 0
        last_sampled_seq = 0
        next_detection_time = 0.0
        next_sample_time = 0.0
        detection_state = {
            "running": False,
            "launched_seq": 0,
            "result_seq": 0,
            "found": False,
            "corners": None,
            "grid": self.grid,
        }
        detection_lock = threading.Lock()

        try:
            while True:
                ok, frame = self._read_frame(frame_source)
                if not ok:
                    raise RuntimeError(f"Could not read from video source: {resolved_source}")

                frame = ensure_bgr_uint8(frame)
                image_size = (frame.shape[1], frame.shape[0])
                display = frame.copy()
                now = time.monotonic()
                auto_detect_roi = self._center_roi(frame.shape)

                should_detect = grid_locked and (recording or self.preview_detection)
                should_detect = should_detect and now >= next_detection_time
                if should_detect:
                    detection_seq = self._start_detection(frame, detection_state, detection_lock, detection_seq)
                    next_detection_time = now + self.detection_interval_sec

                with detection_lock:
                    detecting = detection_state["running"]
                    result_seq = detection_state["result_seq"]
                    grid_found = detection_state["found"]
                    last_corners = detection_state["corners"]
                    detected_grid = detection_state["grid"]

                if grid_found and last_corners is not None:
                    cv2.drawChessboardCorners(display, detected_grid.pattern_size, last_corners, grid_found)
                    if recording and result_seq != last_sampled_seq and now >= next_sample_time:
                        object_points.append(detected_grid.object_points())
                        image_points.append(last_corners.copy())
                        last_sampled_seq = result_seq
                        next_sample_time = now + self.sample_interval_sec

                self._draw_auto_detect_roi(display, auto_detect_roi)
                self._draw_status(
                    display,
                    recording,
                    len(image_points),
                    grid_found,
                    detected_grid,
                    detecting,
                    grid_locked,
                )
                cv2.imshow(self.window_name, display)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    raise RuntimeError("Calibration capture was cancelled.")
                if key == ord("a"):
                    auto_detected = self._auto_detect_grid(frame, auto_detect_roi)
                    if auto_detected is not None:
                        self.grid = auto_detected
                        detected_grid = auto_detected
                        grid_locked = True
                        object_points.clear()
                        image_points.clear()
                        recording = False
                        last_sampled_seq = 0
                        next_detection_time = 0.0
                        next_sample_time = 0.0
                        with detection_lock:
                            detection_state["found"] = False
                            detection_state["corners"] = None
                            detection_state["grid"] = auto_detected
                        self._set_auto_detect_message(
                            f"auto grid: {auto_detected.columns}x{auto_detected.rows}; samples reset"
                        )
                    else:
                        self._set_auto_detect_message("auto grid failed")
                if key == 32 and not recording:
                    if grid_locked:
                        recording = True
                        next_detection_time = 0.0
                        next_sample_time = 0.0
                        with detection_lock:
                            last_sampled_seq = detection_state["result_seq"]
                    else:
                        self._set_auto_detect_message("press a to lock grid first")
                elif key == 32:
                    break
        finally:
            frame_source.release()
            cv2.destroyWindow(self.window_name)

        if image_size is None:
            raise RuntimeError("No frames were captured.")
        return object_points, image_points, image_size, detected_grid

    def calibrate(self) -> dict:
        """Collect points interactively, then solve for camera intrinsics."""
        object_points, image_points, image_size, detected_grid = self.collect_points()
        if len(image_points) < self.min_samples:
            raise RuntimeError(
                f"Need at least {self.min_samples} detected grid views; captured {len(image_points)}. "
                "Check that grid columns/rows are inner corner counts, not square counts."
            )

        rms, camera_matrix, dist_coefficients, _, _ = cv2.calibrateCamera(
            object_points,
            image_points,
            image_size,
            None,
            None,
        )
        return {
            "camera_matrix": camera_matrix,
            "dist_coefficients": dist_coefficients,
            "image_size": list(image_size),
            "rms_reprojection_error": float(rms),
            "grid": {
                "columns": detected_grid.columns,
                "rows": detected_grid.rows,
                "square_size": detected_grid.square_size,
            },
            "samples": len(image_points),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

    def _detect_corners(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grids = [self.grid]
        if self.try_swapped_grid and self.grid.columns != self.grid.rows:
            grids.append(self.grid.swapped())

        for grid in grids:
            found, corners = self._detect_with_grid(gray, grid)
            if found:
                return True, corners, grid
        return False, None, self.grid

    def _detect_with_grid(self, gray, grid):
        if self.use_sb_detector and hasattr(cv2, "findChessboardCornersSB"):
            flags = cv2.CALIB_CB_NORMALIZE_IMAGE
            if self.sb_exhaustive:
                flags += cv2.CALIB_CB_EXHAUSTIVE
            found, corners = cv2.findChessboardCornersSB(
                gray,
                grid.pattern_size,
                flags,
            )
            if found:
                return True, corners.astype(np.float32)

        found, corners = cv2.findChessboardCorners(
            gray,
            grid.pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK,
        )
        if not found:
            return False, corners
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, refined

    def _auto_detect_grid(self, frame, roi):
        x1, y1, x2, y2 = roi
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        candidates = []
        for columns in range(self.auto_detect_min_columns, self.auto_detect_max_columns + 1):
            for rows in range(self.auto_detect_min_rows, self.auto_detect_max_rows + 1):
                if columns == rows:
                    candidates.append((columns * rows, columns, rows))
                else:
                    candidates.append((columns * rows, columns, rows))
        candidates.sort(reverse=True)

        for _area, columns, rows in candidates:
            grid = CalibrationGrid(columns=columns, rows=rows, square_size=self.grid.square_size)
            found, _corners = self._detect_with_grid(gray, grid)
            if found:
                return grid
        return None

    def _open_frame_source(self):
        if should_use_latest_frame_reader(self.source):
            reader = LatestFrameReader(self.source)
            return reader.source, reader
        return open_video(self.source)

    def _read_frame(self, frame_source):
        if isinstance(frame_source, LatestFrameReader):
            return frame_source.read(timeout=1.0)
        return read_capture_frame(frame_source, drop_stale=True, max_grab_frames=4)

    def _start_detection(self, frame, detection_state, detection_lock, detection_seq: int) -> int:
        with detection_lock:
            if detection_state["running"]:
                return detection_seq
            detection_seq += 1
            detection_state["running"] = True
            detection_state["launched_seq"] = detection_seq

        detection_frame = frame.copy()

        def detect():
            found, corners, grid = self._detect_corners(detection_frame)
            with detection_lock:
                detection_state["result_seq"] = detection_seq
                detection_state["found"] = found
                detection_state["corners"] = corners
                detection_state["grid"] = grid
                detection_state["running"] = False

        thread = threading.Thread(target=detect, name="calibration-grid-detector", daemon=True)
        thread.start()
        return detection_seq

    def _center_roi(self, frame_shape):
        height, width = frame_shape[:2]
        roi_width = int(round(width * self.auto_detect_roi_scale))
        roi_height = int(round(height * self.auto_detect_roi_scale))
        x1 = max(0, (width - roi_width) // 2)
        y1 = max(0, (height - roi_height) // 2)
        return x1, y1, min(width, x1 + roi_width), min(height, y1 + roi_height)

    def _draw_auto_detect_roi(self, frame, roi) -> None:
        x1, y1, x2, y2 = roi
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(
            frame,
            "a: auto grid",
            (x1 + 10, max(24, y1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 200, 0),
            2,
        )

    def _set_auto_detect_message(self, message: str) -> None:
        self._auto_detect_message = message
        self._auto_detect_message_until = time.monotonic() + 3.0

    def _draw_status(
        self,
        frame,
        recording: bool,
        sample_count: int,
        grid_found: bool,
        grid: CalibrationGrid,
        detecting: bool,
        grid_locked: bool,
    ) -> None:
        status = "recording" if recording else "press space to record"
        if not grid_locked:
            found = "grid not locked"
        elif grid_found:
            found = "grid found"
        elif detecting:
            found = f"detecting {grid.columns}x{grid.rows}"
        else:
            found = f"looking for {grid.columns}x{grid.rows}"
        auto_message = ""
        if self._auto_detect_message and time.monotonic() < self._auto_detect_message_until:
            auto_message = f" | {self._auto_detect_message}"
        if not grid_locked:
            text = f"press a to lock grid | samples: {sample_count}{auto_message} | space: start/stop | q: cancel"
        else:
            text = f"{status} | {found} | samples: {sample_count}{auto_message} | space: stop/start | a: relock | q: cancel"
        cv2.rectangle(frame, (8, 8), (860, 42), (0, 0, 0), -1)
        cv2.putText(frame, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

"""Fast custom-library target centering with FastSAM point init and LK mask flow."""

from collections import deque
from pathlib import Path
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
SEG_TRACKING_DIR = ROOT_DIR / "seg_tracking"
SRC_DIR = SEG_TRACKING_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segmentors.point_seg import PointSegmentation
from tracking.optical_flow_tracker import OpticalFlowTracker
from ui.video_io import open_video
from utils.config_loader import load_yaml_config, normalize_tracking_config, resolve_config_path
from utils.draw_mask import draw_mask_on_image
from utils.mask_geometry import bbox_center, mask_to_bbox
from utils.opencv_env import configure_opencv_qt_fonts


WINDOW = "SAM custom flow center"

STABILIZE_ESTIMATE_WIDTH = 320
STABILIZE_ESTIMATE_HEIGHT = 180
STABILIZE_ZOOM = 1.04
STABILIZE_SMOOTHING_SECONDS = 0.55

CENTER_ZOOM = 1.08
CENTER_SMOOTHING = 0.72
MAX_CENTER_STEP = 36.0
PANEL_DISPLAY_SIZE = (480, 360)

TRACK_CENTER_CROP_RATIO = 0.68
TRACK_CENTER_MIN_SIDE = 256
FLOW_MIN_CONFIDENCE = 0.36
REFRESH_AFTER_LOST_FRAMES = 2
REFRESH_COOLDOWN_FRAMES = 10
REINITIALIZE_ON_ROI_CHANGE = True

MIN_FEATURES = 60
MAX_CORNERS = 220
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 16
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 2
MIN_TRACKS = 12

MOTION_DEADBAND_SHIFT = 0.25
MOTION_DEADBAND_ANGLE = 0.001
MAX_SHIFT = 120
MAX_ANGLE = 0.35
MAX_CORRECTION_SHIFT = 80
MAX_CORRECTION_ANGLE = 0.25


configure_opencv_qt_fonts()


def load_config(argv):
    config_path = resolve_config_path(SEG_TRACKING_DIR, argv=argv)
    loaded_config = load_yaml_config(config_path)
    config = normalize_tracking_config(SEG_TRACKING_DIR, loaded_config)
    config["output"]["enabled"] = False
    model_path = Path(config["fastsam_model"]).expanduser()
    if not model_path.is_absolute():
        model_path = SEG_TRACKING_DIR / model_path
    config["fastsam_model"] = str(model_path.resolve())
    return config


def estimate_gray(frame):
    height, width = frame.shape[:2]
    scale = min(STABILIZE_ESTIMATE_WIDTH / width, STABILIZE_ESTIMATE_HEIGHT / height, 1.0)
    small_size = (max(2, round(width * scale)), max(2, round(height * scale)))
    small = frame if small_size == (width, height) else cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def detect_features(gray):
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=5,
    )


def deadband(value, threshold):
    return 0.0 if abs(value) < threshold else value


def estimate_motion(prev_gray, curr_gray, prev_pts, scale):
    if prev_pts is None or len(prev_pts) < MIN_FEATURES:
        prev_pts = detect_features(prev_gray)
        if prev_pts is None:
            return np.zeros(3, dtype=np.float32), None

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=LK_WIN_SIZE,
        maxLevel=LK_MAX_LEVEL,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if curr_pts is None or status is None:
        return np.zeros(3, dtype=np.float32), None

    good = status.ravel() == 1
    if np.count_nonzero(good) < MIN_TRACKS:
        return np.zeros(3, dtype=np.float32), None

    src_pts = prev_pts[good]
    dst_pts = curr_pts[good]
    matrix, inliers = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=500,
        confidence=0.99,
    )
    next_pts = dst_pts[inliers.ravel() == 1].reshape(-1, 1, 2) if inliers is not None else dst_pts
    if matrix is None:
        return np.zeros(3, dtype=np.float32), next_pts

    dx = deadband(float(matrix[0, 2]) / max(scale, 1e-6), MOTION_DEADBAND_SHIFT)
    dy = deadband(float(matrix[1, 2]) / max(scale, 1e-6), MOTION_DEADBAND_SHIFT)
    da = deadband(float(np.arctan2(matrix[1, 0], matrix[0, 0])), MOTION_DEADBAND_ANGLE)
    if abs(dx) > MAX_SHIFT or abs(dy) > MAX_SHIFT or abs(da) > MAX_ANGLE:
        return np.zeros(3, dtype=np.float32), next_pts
    return np.array([dx, dy, da], dtype=np.float32), next_pts


def smooth_trajectory(history, sigma):
    samples = np.asarray(history, dtype=np.float32)
    if len(samples) == 1:
        return samples[0]
    distances = np.arange(len(samples) - 1, -1, -1, dtype=np.float32)
    weights = np.exp(-(distances * distances) / (2.0 * sigma * sigma))
    weights /= np.sum(weights)
    return np.sum(samples * weights[:, None], axis=0).astype(np.float32)


def warp_matrix(correction, width, height, zoom):
    dx, dy, da = correction
    cos_a = np.cos(da)
    sin_a = np.sin(da)
    matrix = np.zeros((2, 3), dtype=np.float32)
    matrix[0, 0] = zoom * cos_a
    matrix[0, 1] = -zoom * sin_a
    matrix[1, 0] = zoom * sin_a
    matrix[1, 1] = zoom * cos_a
    matrix[0, 2] = dx + (1.0 - zoom) * width / 2
    matrix[1, 2] = dy + (1.0 - zoom) * height / 2
    return matrix


class AffineStabilizer:
    def __init__(self, fps):
        smoothing_window = max(2, round(float(fps) * STABILIZE_SMOOTHING_SECONDS))
        self.smoothing_sigma = max(1.0, smoothing_window / 2.5)
        self.trajectory_history = deque([np.zeros(3, dtype=np.float32)], maxlen=smoothing_window)
        self.prev_gray = None
        self.prev_scale = 1.0
        self.prev_pts = None
        self.trajectory = np.zeros(3, dtype=np.float32)

    def stabilize(self, frame, mask=None):
        height, width = frame.shape[:2]
        curr_gray, curr_scale = estimate_gray(frame)
        if self.prev_gray is None:
            self.prev_gray = curr_gray
            self.prev_scale = curr_scale
            self.prev_pts = detect_features(curr_gray)
            return frame.copy(), None if mask is None else (mask > 0).astype(np.uint8)

        motion, self.prev_pts = estimate_motion(self.prev_gray, curr_gray, self.prev_pts, min(self.prev_scale, curr_scale))
        self.trajectory += motion
        self.trajectory_history.append(self.trajectory.copy())
        correction = smooth_trajectory(self.trajectory_history, self.smoothing_sigma) - self.trajectory
        correction[0] = np.clip(correction[0], -MAX_CORRECTION_SHIFT, MAX_CORRECTION_SHIFT)
        correction[1] = np.clip(correction[1], -MAX_CORRECTION_SHIFT, MAX_CORRECTION_SHIFT)
        correction[2] = np.clip(correction[2], -MAX_CORRECTION_ANGLE, MAX_CORRECTION_ANGLE)
        matrix = warp_matrix(correction, width, height, STABILIZE_ZOOM)
        stabilized = cv2.warpAffine(frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if mask is None:
            stabilized_mask = None
        else:
            stabilized_mask = cv2.warpAffine(
                (mask > 0).astype(np.uint8),
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        self.prev_gray = curr_gray
        self.prev_scale = curr_scale
        return stabilized, stabilized_mask


def frame_provider(source):
    _source, capture = open_video(source)

    def read_frame():
        ok, frame = capture.read()
        return frame if ok else None

    return capture, read_frame


def make_segmentor(config):
    return PointSegmentation(
        model_path=config["fastsam_model"],
        image_size=config["tracker"]["image_size"],
        load_mode=config["loading"]["fastsam_shared"],
    )


def make_flow_tracker(config):
    flow_config = dict(config["tracker"]["optical_flow"])
    flow_config["enabled"] = True
    flow_config["tracking_only"] = True
    flow_config["transform_model"] = "adaptive"
    flow_config["refresh_on_low_confidence"] = False
    return OpticalFlowTracker.from_config(flow_config)


def select_initial_mask(config, segmentor):
    capture, read_frame = frame_provider(config["source"])
    try:
        prompt_frame, point = select_live_point(read_frame)
    finally:
        capture.release()

    mask = segmentor.segment(prompt_frame, point)
    if mask is None:
        raise RuntimeError("FastSAM did not return a mask for the selected point.")
    return prompt_frame, (mask > 0).astype(np.uint8), point


def select_live_point(read_frame):
    window_name = "Select target"
    state = {"point": None, "frame": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and state["frame"] is not None:
            state["point"] = [x, y]

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            frame = read_frame()
            if frame is None:
                continue
            state["frame"] = frame.copy()
            display = frame.copy()
            cv2.putText(
                display,
                "Left click target | q: cancel",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            if state["point"] is not None:
                cv2.circle(display, tuple(state["point"]), 8, (0, 0, 255), -1)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or key == 27:
                raise RuntimeError("Prompt selection cancelled.")
            if state["point"] is not None:
                return state["frame"], state["point"]
    finally:
        cv2.destroyWindow(window_name)


def mask_center(mask):
    binary = (mask > 0).astype(np.uint8)
    moments = cv2.moments(binary)
    if moments["m00"] > 0:
        return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)
    bbox = mask_to_bbox(binary)
    if bbox is None:
        return None
    return np.array(bbox_center(bbox), dtype=np.float32)


def crop_to_roi(frame, roi):
    x1, y1, x2, y2 = roi
    return frame[y1:y2, x1:x2]


def mask_to_roi(mask, roi):
    x1, y1, x2, y2 = roi
    return (mask[y1:y2, x1:x2] > 0).astype(np.uint8)


def roi_mask_to_centered_frame(mask, roi, frame_shape):
    full = np.zeros(frame_shape[:2], dtype=np.uint8)
    x1, y1, x2, y2 = roi
    full[y1:y2, x1:x2] = (mask > 0).astype(np.uint8)
    return full


def center_crop_roi(frame_shape):
    height, width = frame_shape[:2]
    side = int(round(min(width, height) * TRACK_CENTER_CROP_RATIO))
    side = max(32, min(max(side, TRACK_CENTER_MIN_SIDE), width, height))
    cx, cy = width // 2, height // 2
    left = max(0, min(cx - side // 2, width - side))
    top = max(0, min(cy - side // 2, height - side))
    return [left, top, left + side, top + side]


def warp_centered_frame_and_mask(frame, mask, offset):
    height, width = frame.shape[:2]
    matrix = center_warp_matrix(offset, width, height)
    centered = cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if mask is None:
        return centered, None
    centered_mask = cv2.warpAffine(
        (mask > 0).astype(np.uint8),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return centered, centered_mask


def point_in_roi_from_mask(mask, roi):
    center = mask_center(mask)
    if center is None:
        return None
    x1, y1, x2, y2 = roi
    x = int(round(np.clip(center[0] - x1, 0, max(0, x2 - x1 - 1))))
    y = int(round(np.clip(center[1] - y1, 0, max(0, y2 - y1 - 1))))
    return [x, y]


def refresh_segmentation(segmentor, centered_frame, centered_mask, tracking_roi):
    point = point_in_roi_from_mask(centered_mask, tracking_roi)
    if point is None:
        point = [
            (tracking_roi[2] - tracking_roi[0]) // 2,
            (tracking_roi[3] - tracking_roi[1]) // 2,
        ]
    roi_frame = crop_to_roi(centered_frame, tracking_roi)
    roi_mask = segmentor.segment(roi_frame, point)
    if roi_mask is None or np.count_nonzero(roi_mask) < 16:
        return None
    return roi_mask_to_centered_frame(roi_mask, tracking_roi, centered_frame.shape)


def initialize_center_flow(flow_tracker, centered_frame, centered_mask, tracking_roi):
    ok = flow_tracker.initialize_tracking(
        crop_to_roi(centered_frame, tracking_roi),
        mask_to_roi(centered_mask, tracking_roi),
    )
    return ok


def track_center_flow(flow_tracker, centered_frame, tracking_roi):
    roi_frame = crop_to_roi(centered_frame, tracking_roi)
    result = flow_tracker.track_mask(roi_frame)
    if result is None:
        return None, None
    return roi_mask_to_centered_frame(result.mask, tracking_roi, centered_frame.shape), result


def update_center_offset(offset, target, frame_shape):
    if target is None:
        return offset
    height, width = frame_shape[:2]
    frame_center = np.array([width * 0.5, height * 0.5], dtype=np.float32)
    desired = frame_center - target
    next_offset = (CENTER_SMOOTHING * offset) + ((1.0 - CENTER_SMOOTHING) * desired)
    delta = np.clip(next_offset - offset, -MAX_CENTER_STEP, MAX_CENTER_STEP)
    return offset + delta


def center_warp_matrix(offset, width, height):
    return np.array(
        [
            [CENTER_ZOOM, 0.0, offset[0] + (1.0 - CENTER_ZOOM) * width * 0.5],
            [0.0, CENTER_ZOOM, offset[1] + (1.0 - CENTER_ZOOM) * height * 0.5],
        ],
        dtype=np.float32,
    )


def draw_crosshair(frame, color):
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.line(frame, (cx - 24, cy), (cx + 24, cy), color, 1)
    cv2.line(frame, (cx, cy - 24), (cx, cy + 24), color, 1)


def draw_center_error(frame, target):
    draw_crosshair(frame, (255, 255, 255))
    if target is None:
        return
    target_pt = tuple(np.round(target).astype(int))
    center_pt = (frame.shape[1] // 2, frame.shape[0] // 2)
    cv2.circle(frame, target_pt, 5, (0, 0, 255), -1)
    cv2.line(frame, target_pt, center_pt, (0, 0, 255), 2)


def label(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def fit_panel(frame):
    tile_width, tile_height = PANEL_DISPLAY_SIZE
    height, width = frame.shape[:2]
    scale = min(tile_width / float(width), tile_height / float(height))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
    top = (tile_height - resized_height) // 2
    left = (tile_width - resized_width) // 2
    tile[top : top + resized_height, left : left + resized_width] = resized
    return tile


def make_grid(raw, flow_view, error, centered):
    panels = [
        label(fit_panel(raw), "1 raw"),
        label(fit_panel(flow_view), "2 centered tracking crop"),
        label(fit_panel(error), "3 centered frame error"),
        label(fit_panel(centered), "4 tracked crop output"),
    ]
    return cv2.vconcat([cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])])


def main(argv=None):
    config = load_config(sys.argv[1:] if argv is None else argv)
    source = config["source"]
    segmentor = make_segmentor(config)
    flow_tracker = make_flow_tracker(config)
    prompt_frame, current_mask, point = select_initial_mask(config, segmentor)

    _source, capture = open_video(source)
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    effective_fps = float(source_fps) if source_fps and source_fps > 0 else 30.0
    stabilizer = AffineStabilizer(effective_fps)
    stabilized_prompt, stabilized_mask = stabilizer.stabilize(prompt_frame, current_mask)
    target = mask_center(stabilized_mask)
    if target is None:
        capture.release()
        raise RuntimeError("Selected mask did not have a usable center.")
    frame_center = np.array([stabilized_prompt.shape[1] * 0.5, stabilized_prompt.shape[0] * 0.5], dtype=np.float32)
    offset = frame_center - target
    centered_prompt, centered_mask = warp_centered_frame_and_mask(stabilized_prompt, stabilized_mask, offset)
    current_mask = centered_mask
    tracking_roi = center_crop_roi(centered_prompt.shape)
    if not initialize_center_flow(flow_tracker, centered_prompt, current_mask, tracking_roi):
        capture.release()
        raise RuntimeError("Could not initialize optical-flow tracking from the selected mask.")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    lost_frames = 0
    frame_index = 0
    last_refresh_frame = -10_000_000
    display_fps = None
    last_time = None

    print(f"Tracking source: {source}")
    print("Tracking path: centered-frame crop only + PointSegmentation refresh + OpticalFlowTracker")
    print("Display path: raw input + centered tracking frame/crop")
    print("Press q or Esc to quit.")

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frame_index += 1
            now = time.perf_counter()
            if last_time is not None:
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
            last_time = now

            stabilized, _unused = stabilizer.stabilize(frame)
            centered_tracking_frame, _unused_mask = warp_centered_frame_and_mask(stabilized, None, offset)
            tracking_roi = center_crop_roi(centered_tracking_frame.shape)
            proposed_centered_mask, result = track_center_flow(flow_tracker, centered_tracking_frame, tracking_roi)
            status = "flow"
            if result is None or result.confidence < FLOW_MIN_CONFIDENCE:
                lost_frames += 1
                status = "hold"
                if lost_frames >= REFRESH_AFTER_LOST_FRAMES and frame_index - last_refresh_frame >= REFRESH_COOLDOWN_FRAMES:
                    refreshed_centered_mask = refresh_segmentation(
                        segmentor,
                        centered_tracking_frame,
                        current_mask,
                        tracking_roi,
                    )
                    last_refresh_frame = frame_index
                    if refreshed_centered_mask is not None:
                        current_mask = refreshed_centered_mask
                        initialize_center_flow(flow_tracker, centered_tracking_frame, current_mask, tracking_roi)
                        lost_frames = 0
                        status = "center-refresh"
                    else:
                        flow_tracker.reset()
                        initialize_center_flow(flow_tracker, centered_tracking_frame, current_mask, tracking_roi)
                        status = "refresh-failed"
            else:
                current_mask = proposed_centered_mask
                lost_frames = 0

            target = mask_center(current_mask)
            offset = update_center_offset(offset, target, centered_tracking_frame.shape)
            if REINITIALIZE_ON_ROI_CHANGE and frame_index % 8 == 0:
                initialize_center_flow(flow_tracker, centered_tracking_frame, current_mask, tracking_roi)

            raw = frame.copy()
            draw_crosshair(raw, (255, 255, 255))
            tracking_crop = crop_to_roi(centered_tracking_frame, tracking_roi)
            tracking_mask_crop = mask_to_roi(current_mask, tracking_roi)
            flow_view = draw_mask_on_image(tracking_crop, tracking_mask_crop, color=(0, 255, 0), alpha=0.35)
            draw_crosshair(flow_view, (255, 255, 0))
            if display_fps is not None:
                cv2.putText(
                    flow_view,
                    f"{status}  fps {display_fps:.1f}",
                    (16, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            error_view = draw_mask_on_image(centered_tracking_frame, current_mask, color=(0, 255, 0), alpha=0.35)
            draw_center_error(error_view, target)
            centered = flow_view.copy()

            cv2.imshow(WINDOW, make_grid(raw, flow_view, error_view, centered))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

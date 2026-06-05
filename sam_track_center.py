"""Use the normal seg_tracking tracker, then stabilize and center its output."""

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

from camera_tools import CameraDewarper
from tracking import VideoMaskTracker
from ui.prompt_resolution import resolve_prompt
from ui.render import render_tracking_frame
from ui.video_io import open_video
from utils.config_loader import load_yaml_config, normalize_tracking_config, resolve_config_path
from utils.draw_mask import draw_mask_on_image
from utils.mask_geometry import mask_to_bbox


WINDOW = "SAM track stabilize center"

DEFAULT_VIEW_CONFIG = {
    "stabilizer": {
        "enabled": True,
        "estimate_width": 320,
        "estimate_height": 180,
        "zoom": 1.04,
        "smoothing_seconds": 0.6,
        "min_features": 60,
        "max_corners": 220,
        "quality_level": 0.01,
        "min_distance": 16,
        "lk_win_size": [21, 21],
        "lk_max_level": 2,
        "min_tracks": 12,
        "motion_deadband_shift": 0.25,
        "motion_deadband_angle": 0.001,
        "max_shift": 120,
        "max_angle": 0.35,
        "max_correction_shift": 80,
        "max_correction_angle": 0.25,
    },
    "centering": {
        "zoom": 1.08,
        "smoothing": 0.72,
        "max_step": 36.0,
        "crop_scale": 2.4,
        "crop_min_side_ratio": 0.36,
    },
    "display": {
        "panel_width": 480,
        "panel_height": 360,
    },
}


def merge_config(defaults, overrides):
    merged = {}
    for key, default_value in defaults.items():
        override_value = overrides.get(key) if isinstance(overrides, dict) else None
        if isinstance(default_value, dict):
            merged[key] = merge_config(default_value, override_value or {})
        else:
            merged[key] = default_value if override_value is None else override_value
    return merged


def estimate_gray(frame, estimate_width, estimate_height):
    height, width = frame.shape[:2]
    scale = min(estimate_width / width, estimate_height / height, 1.0)
    small_size = (max(2, round(width * scale)), max(2, round(height * scale)))
    if small_size == (width, height):
        small = frame
    else:
        small = cv2.resize(frame, small_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def detect_features(gray, motion_config):
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=int(motion_config["max_corners"]),
        qualityLevel=float(motion_config["quality_level"]),
        minDistance=float(motion_config["min_distance"]),
        blockSize=5,
    )


def deadband(value, threshold):
    return 0.0 if abs(value) < threshold else value


def estimate_motion(prev_gray, curr_gray, prev_pts, scale, motion_config):
    if prev_pts is None or len(prev_pts) < int(motion_config["min_features"]):
        prev_pts = detect_features(prev_gray, motion_config)
        if prev_pts is None:
            return np.zeros(3, dtype=np.float32), None

    lk_win_size = tuple(int(value) for value in motion_config["lk_win_size"])
    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=lk_win_size,
        maxLevel=int(motion_config["lk_max_level"]),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )
    if curr_pts is None or status is None:
        return np.zeros(3, dtype=np.float32), None

    good = status.ravel() == 1
    if np.count_nonzero(good) < int(motion_config["min_tracks"]):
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

    dx = deadband(float(matrix[0, 2]) / max(scale, 1e-6), float(motion_config["motion_deadband_shift"]))
    dy = deadband(float(matrix[1, 2]) / max(scale, 1e-6), float(motion_config["motion_deadband_shift"]))
    da = deadband(float(np.arctan2(matrix[1, 0], matrix[0, 0])), float(motion_config["motion_deadband_angle"]))

    if (
        abs(dx) > float(motion_config["max_shift"])
        or abs(dy) > float(motion_config["max_shift"])
        or abs(da) > float(motion_config["max_angle"])
    ):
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


def clamp_correction(correction, motion_config):
    max_shift = float(motion_config["max_correction_shift"])
    max_angle = float(motion_config["max_correction_angle"])
    correction[0] = np.clip(correction[0], -max_shift, max_shift)
    correction[1] = np.clip(correction[1], -max_shift, max_shift)
    correction[2] = np.clip(correction[2], -max_angle, max_angle)
    return correction


def warp_matrix(correction, width, height, zoom=1.0):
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
    """Realtime affine stabilizer from the main-branch Jetson workflow."""

    def __init__(self, fps, config):
        self.config = config
        smoothing_window = max(2, round(float(fps) * float(config["smoothing_seconds"])))
        self.smoothing_sigma = max(1.0, smoothing_window / 2.5)
        self.trajectory_history = deque([np.zeros(3, dtype=np.float32)], maxlen=smoothing_window)
        self.prev_gray = None
        self.prev_scale = 1.0
        self.prev_pts = None
        self.trajectory = np.zeros(3, dtype=np.float32)

    def stabilize(self, frame, mask):
        if not self.config["enabled"]:
            return frame.copy(), (mask > 0).astype(np.uint8)

        height, width = frame.shape[:2]
        curr_gray, curr_scale = estimate_gray(
            frame,
            int(self.config["estimate_width"]),
            int(self.config["estimate_height"]),
        )
        if self.prev_gray is None:
            self.prev_gray = curr_gray
            self.prev_scale = curr_scale
            self.prev_pts = detect_features(curr_gray, self.config)
            return frame.copy(), (mask > 0).astype(np.uint8)

        motion, self.prev_pts = estimate_motion(
            self.prev_gray,
            curr_gray,
            self.prev_pts,
            min(self.prev_scale, curr_scale),
            self.config,
        )
        self.trajectory += motion
        self.trajectory_history.append(self.trajectory.copy())
        correction = smooth_trajectory(self.trajectory_history, self.smoothing_sigma) - self.trajectory
        correction = clamp_correction(correction, self.config)
        matrix = warp_matrix(correction, width, height, float(self.config["zoom"]))
        stabilized = cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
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


def mask_center(mask):
    binary = (mask > 0).astype(np.uint8)
    moments = cv2.moments(binary)
    if moments["m00"] > 0:
        return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)
    bbox = mask_to_bbox(binary)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)


def center_warp_matrix(offset, width, height, center_config):
    zoom = float(center_config["zoom"])
    return np.array(
        [
            [zoom, 0.0, offset[0] + (1.0 - zoom) * width * 0.5],
            [0.0, zoom, offset[1] + (1.0 - zoom) * height * 0.5],
        ],
        dtype=np.float32,
    )


def crop_center_target(frame, mask, center_config):
    height, width = frame.shape[:2]
    bbox = mask_to_bbox(mask)
    if bbox is None:
        side = int(round(min(width, height) * float(center_config["crop_min_side_ratio"])))
    else:
        x1, y1, x2, y2 = bbox
        target_side = max(x2 - x1, y2 - y1)
        side = int(round(target_side * float(center_config["crop_scale"])))
        min_side = int(round(min(width, height) * float(center_config["crop_min_side_ratio"])))
        side = max(side, min_side)
    side = max(32, min(side, width, height))
    cx, cy = width // 2, height // 2
    left = max(0, min(cx - side // 2, width - side))
    top = max(0, min(cy - side // 2, height - side))
    return frame[top : top + side, left : left + side].copy()


def centered_view(frame, mask, offset, center_config):
    height, width = frame.shape[:2]
    matrix = center_warp_matrix(offset, width, height, center_config)
    centered = cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    centered_mask = cv2.warpAffine(
        (mask > 0).astype(np.uint8),
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    centered = draw_mask_on_image(centered, centered_mask, color=(0, 255, 0), alpha=0.35)
    centered = crop_center_target(centered, centered_mask, center_config)
    draw_crosshair(centered, (0, 255, 0))
    return centered


def update_center_offset(offset, target, frame_shape, center_config):
    if target is None:
        return offset
    height, width = frame_shape[:2]
    frame_center = np.array([width * 0.5, height * 0.5], dtype=np.float32)
    desired = frame_center - target
    smoothing = float(center_config["smoothing"])
    next_offset = (smoothing * offset) + ((1.0 - smoothing) * desired)
    max_step = float(center_config["max_step"])
    delta = np.clip(next_offset - offset, -max_step, max_step)
    return offset + delta


def draw_crosshair(frame, color):
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.line(frame, (cx - 24, cy), (cx + 24, cy), color, 1)
    cv2.line(frame, (cx, cy - 24), (cx, cy + 24), color, 1)


def draw_center_error(frame, target):
    draw_crosshair(frame, (255, 255, 255))
    if target is None:
        return
    height, width = frame.shape[:2]
    target_pt = tuple(np.round(target).astype(int))
    center_pt = (width // 2, height // 2)
    cv2.circle(frame, target_pt, 5, (0, 0, 255), -1)
    cv2.line(frame, target_pt, center_pt, (0, 0, 255), 2)


def label(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def fit_panel(frame, display_config):
    tile_width = int(display_config["panel_width"])
    tile_height = int(display_config["panel_height"])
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


def make_grid(raw, tracked, error, centered, display_config):
    panels = [
        label(fit_panel(raw, display_config), "1 raw"),
        label(fit_panel(tracked, display_config), "2 vid_track mask"),
        label(fit_panel(error, display_config), "3 stabilized center error"),
        label(fit_panel(centered, display_config), "4 stabilized centered crop"),
    ]
    return cv2.vconcat([cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])])


def load_config(argv):
    config_path = resolve_config_path(SEG_TRACKING_DIR, argv=argv)
    loaded_config = load_yaml_config(config_path)
    config = normalize_tracking_config(SEG_TRACKING_DIR, loaded_config)
    config["sam_track_center"] = merge_config(DEFAULT_VIEW_CONFIG, loaded_config.get("sam_track_center", {}))
    config["output"]["enabled"] = False
    model_path = Path(config["fastsam_model"]).expanduser()
    if not model_path.is_absolute():
        model_path = SEG_TRACKING_DIR / model_path
    config["fastsam_model"] = str(model_path.resolve())
    return config


def source_effective_fps(source):
    _source_for_fps, fps_capture = open_video(source)
    try:
        source_fps = fps_capture.get(cv2.CAP_PROP_FPS)
    finally:
        fps_capture.release()
    return float(source_fps) if source_fps and source_fps > 0 else 30.0


def build_tracker(config, effective_fps):
    try:
        return VideoMaskTracker.from_config_dict(config, effective_fps=effective_fps)
    except (AttributeError, ModuleNotFoundError) as exc:
        message = str(exc)
        clip_problem = "float8_e8m0fnu" in message or "CLIPModel" in message or "Blip" in message
        if not clip_problem or config["runtime"].get("disable_clip"):
            raise
        print("CLIP/BLIP could not load in this environment; retrying with runtime.disable_clip=true.")
        config["runtime"]["disable_clip"] = True
        return VideoMaskTracker.from_config_dict(config, effective_fps=effective_fps)


def build_frame_transform(config):
    camera_name = config.get("camera_name")
    if camera_name is None:
        return None
    camera_name = str(camera_name).strip()
    if not camera_name:
        return None
    dewarper = CameraDewarper(camera_name, calibration_dir=ROOT_DIR / "callibration_matrices")
    return dewarper.dewarp


def main(argv=None):
    config = load_config(sys.argv[1:] if argv is None else argv)
    view_config = config["sam_track_center"]
    stabilizer_config = view_config["stabilizer"]
    center_config = view_config["centering"]
    display_config = view_config["display"]
    source = config["source"]
    effective_fps = source_effective_fps(source)
    tracker = build_tracker(config, effective_fps)
    frame_transform = build_frame_transform(config)
    prompt_frame, point, bbox, text_prompt = resolve_prompt(
        config,
        source,
        prewarm=tracker.prepare_first_frame,
        frame_transform=frame_transform,
    )
    stabilizer = AffineStabilizer(effective_fps, stabilizer_config)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    offset = np.zeros(2, dtype=np.float32)
    display_fps = None
    last_time = None

    print(f"Tracking source: {source}")
    print("Tracking path: same VideoMaskTracker.track() path as vid_track.py")
    print(
        f"Display path: affine stabilization {stabilizer_config['enabled']}, "
        f"estimate {stabilizer_config['estimate_width']}x{stabilizer_config['estimate_height']}, centered crop"
    )
    print(
        "Identity lock: sticky, "
        f"global confirm {config['tracker']['global_confirm_frames']} frames, "
        f"recovery threshold {config['tracker']['recovery_reid_threshold']:.2f}"
    )
    print("Press q or Esc to quit.")

    try:
        for tracked in tracker.track(
            source,
            point=point,
            bbox=bbox,
            text_prompt=text_prompt,
            initial_frame=prompt_frame,
            initial_fps=effective_fps,
            frame_transform=frame_transform,
        ):
            now = time.perf_counter()
            if last_time is not None:
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
            last_time = now

            frame = tracked["frame"]
            mask = tracked["mask"]
            stabilized, stabilized_mask = stabilizer.stabilize(frame, mask)
            target = mask_center(stabilized_mask)
            offset = update_center_offset(offset, target, stabilized.shape, center_config)

            raw = frame.copy()
            draw_crosshair(raw, (255, 255, 255))
            tracked_view = render_tracking_frame(
                frame,
                mask,
                tracked["bbox"],
                tracked["frame_index"],
                tracked["missed_frames"],
                reid_score=tracked.get("reid_score"),
                recovery_mode=tracked.get("recovery_mode", "local"),
                fps=display_fps,
                draw_mask=config["runtime"]["draw_masks"],
                draw_bbox=True,
            )
            error_view = draw_mask_on_image(stabilized, stabilized_mask, color=(0, 255, 0), alpha=0.35)
            draw_center_error(error_view, target)
            centered = centered_view(stabilized, stabilized_mask, offset, center_config)

            cv2.imshow(WINDOW, make_grid(raw, tracked_view, error_view, centered, display_config))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

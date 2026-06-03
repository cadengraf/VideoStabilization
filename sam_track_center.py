from pathlib import Path
import sys
import time

import cv2
import numpy as np


SEG_TRACKING_ROOT = Path(__file__).resolve().parent / "seg_tracking_sam"
SEG_TRACKING_SRC = SEG_TRACKING_ROOT / "src"
if str(SEG_TRACKING_SRC) not in sys.path:
    sys.path.insert(0, str(SEG_TRACKING_SRC))

from tracking import VideoMaskTracker
from ui.render import render_tracking_frame
from ui.video_io import read_first_frame
from utils.config_loader import load_yaml_config, normalize_tracking_config
from utils.draw_mask import draw_mask_on_image
from utils.loading import preload_configured_components
from utils.opencv_env import configure_opencv_qt_fonts


SOURCE = "/dev/video0"
CONFIG_PATH = SEG_TRACKING_ROOT / "configs"
WINDOW = "sam point lock"

LOCK_SMOOTHING = 0.7
MAX_STEP = 32
BORDER_ZOOM = 1.08


def load_config():
    config = normalize_tracking_config(SEG_TRACKING_ROOT, load_yaml_config(CONFIG_PATH))
    config["source"] = SOURCE
    config["output"]["enabled"] = False
    config["runtime"]["draw_masks"] = True
    config["runtime"]["draw_bboxes"] = True
    config["runtime"]["debug_tracking"] = False
    return config


def select_point(frame):
    selected = {"point": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected["point"] = [x, y]

    cv2.namedWindow("select SAM point", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("select SAM point", on_mouse)

    while selected["point"] is None:
        display = frame.copy()
        cv2.putText(
            display,
            "Left click target point | q: cancel",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow("select SAM point", display)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            raise RuntimeError("Point selection cancelled")

    cv2.destroyWindow("select SAM point")
    return selected["point"]


def mask_center(mask, bbox):
    if mask is not None:
        moments = cv2.moments((mask > 0).astype(np.uint8))
        if moments["m00"] > 0:
            return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)

    return None


def lock_matrix(offset, width, height):
    return np.array(
        [
            [BORDER_ZOOM, 0, offset[0] + (1.0 - BORDER_ZOOM) * width / 2],
            [0, BORDER_ZOOM, offset[1] + (1.0 - BORDER_ZOOM) * height / 2],
        ],
        dtype=np.float32,
    )


def draw_crosshair(frame, color):
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    cv2.line(frame, (cx - 22, cy), (cx + 22, cy), color, 1)
    cv2.line(frame, (cx, cy - 22), (cx, cy + 22), color, 1)


def label(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    return frame


def resize_like(frame, size):
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def make_grid(raw, mask_view, error_view, centered):
    size = (raw.shape[1], raw.shape[0])
    panels = [
        label(raw, "1 raw"),
        label(resize_like(mask_view, size), "2 SAM tracked mask"),
        label(resize_like(error_view, size), "3 target center error"),
        label(resize_like(centered, size), "4 centered output"),
    ]
    return cv2.vconcat([cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])])


def centered_view(frame, mask, offset):
    height, width = frame.shape[:2]
    matrix = lock_matrix(offset, width, height)
    centered = cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    if mask is not None:
        centered_mask = cv2.warpAffine(
            (mask > 0).astype(np.uint8),
            matrix,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        centered = draw_mask_on_image(centered, centered_mask, color=(0, 255, 0), alpha=0.35)
    draw_crosshair(centered, (0, 255, 0))
    return centered


def main():
    configure_opencv_qt_fonts()
    config = load_config()

    first_frame = read_first_frame(config["source"])
    point = config["prompt"].get("point") or select_point(first_frame)

    source = config["source"]
    fps = 30.0
    tracker = VideoMaskTracker.from_config_dict(config, effective_fps=fps)
    preload_configured_components(config)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    smoothed_offset = np.zeros(2, dtype=np.float32)
    last_time = None
    display_fps = None

    for tracked in tracker.track(source, point=point):
        now = time.perf_counter()
        if last_time is not None:
            instant_fps = 1.0 / max(now - last_time, 1e-6)
            display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
        last_time = now

        frame = tracked["frame"]
        mask = tracked["mask"]
        bbox = tracked["bbox"]
        height, width = frame.shape[:2]
        target = mask_center(mask, bbox)
        if target is not None and tracked["missed_frames"] == 0:
            desired_offset = np.array([width / 2, height / 2], dtype=np.float32) - target
            next_offset = LOCK_SMOOTHING * smoothed_offset + (1.0 - LOCK_SMOOTHING) * desired_offset
            smoothed_offset += np.clip(next_offset - smoothed_offset, -MAX_STEP, MAX_STEP)

        raw = frame.copy()
        draw_crosshair(raw, (255, 255, 255))

        mask_view = render_tracking_frame(
            frame,
            mask,
            bbox,
            tracked["frame_index"],
            tracked["missed_frames"],
            reid_score=tracked.get("reid_score"),
            recovery_mode=tracked.get("recovery_mode", "local"),
            fps=display_fps,
            draw_mask=True,
            draw_bbox=True,
        )

        error_view = mask_view.copy()
        if target is not None:
            target_i = tuple(np.round(target).astype(int))
            center_i = (width // 2, height // 2)
            cv2.circle(error_view, target_i, 5, (0, 0, 255), -1)
            cv2.line(error_view, target_i, center_i, (0, 0, 255), 2)
            draw_crosshair(error_view, (255, 255, 255))

        centered = centered_view(frame, mask, smoothed_offset)
        cv2.imshow(WINDOW, make_grid(raw, mask_view, error_view, centered))

        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

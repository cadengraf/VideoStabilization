from pathlib import Path
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np


SEG_TRACKING_ROOT = Path(__file__).resolve().parent / "seg_tracking"
SEG_TRACKING_SRC = SEG_TRACKING_ROOT / "src"
if str(SEG_TRACKING_SRC) not in sys.path:
    sys.path.insert(0, str(SEG_TRACKING_SRC))

from segmentors.point_seg import PointSegmentation
from tracking.optical_flow_tracker import OpticalFlowTracker
from utils.draw_mask import draw_mask_on_image
from utils.mask_geometry import mask_to_bbox


SOURCE = "/dev/video0"
WIDTH = 640
HEIGHT = 480
FPS = 30

FASTSAM_MODEL = str(SEG_TRACKING_ROOT / "FastSAM-s.pt")
FASTSAM_IMAGE_SIZE = 640

WINDOW = "sam point lock"
LOCK_SMOOTHING = 0.7
MAX_STEP = 32
BORDER_ZOOM = 1.08


def open_camera():
    source = int(SOURCE) if str(SOURCE).isdigit() else SOURCE
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {SOURCE!r}")
    return cap


def select_live_point(cap):
    selected = {"point": None, "frame": None, "latest": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected["point"] = [x, y]
            selected["frame"] = None if selected["latest"] is None else selected["latest"].copy()

    window = "tap SAM target"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    while selected["point"] is None:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera stopped while waiting for point selection")
        selected["latest"] = frame

        display = frame.copy()
        cv2.putText(
            display,
            "Live selection: tap target | q: cancel",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window, display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise RuntimeError("Point selection cancelled")

    cv2.destroyWindow(window)
    return selected["frame"], selected["point"]


def mask_center(mask):
    moments = cv2.moments((mask > 0).astype(np.uint8))
    if moments["m00"] > 0:
        return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float32)

    bbox = mask_to_bbox(mask)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)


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


def draw_bbox(frame, mask, color):
    bbox = mask_to_bbox(mask)
    if bbox is None:
        return
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)


def label(frame, text):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    return frame


def make_grid(raw, mask_view, error_view, centered):
    panels = [
        label(raw, "1 raw"),
        label(mask_view, "2 SAM mask + optical flow"),
        label(error_view, "3 target center error"),
        label(centered, "4 centered output"),
    ]
    return cv2.vconcat([cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])])


def centered_view(frame, mask, offset):
    height, width = frame.shape[:2]
    matrix = lock_matrix(offset, width, height)
    centered = cv2.warpAffine(frame, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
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


def initialize_target(cap, segmentor):
    frame, point = select_live_point(cap)
    if frame is None:
        raise RuntimeError("No frame was captured for the selected point")

    mask = segmentor.segment(frame, point)
    if mask is None:
        raise RuntimeError("FastSAM did not return a mask for that point")

    tracker = OpticalFlowTracker(
        resize_width=320,
        min_confidence=0.35,
        max_points=500,
        grid_step=8,
        min_tracked_points=18,
        transform_model="affine",
        kalman_enabled=True,
        segmentation_check_interval=0,
    )
    if not tracker.initialize_tracking(frame, mask):
        raise RuntimeError("Could not initialize optical-flow tracking from the selected mask")

    return frame, mask, tracker


def main():
    cap = open_camera()
    segmentor = PointSegmentation(
        model_path=FASTSAM_MODEL,
        image_size=FASTSAM_IMAGE_SIZE,
        load_mode="startup",
    )
    frame, mask, tracker = initialize_target(cap, segmentor)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    smoothed_offset = np.zeros(2, dtype=np.float32)
    display_fps = None
    last_time = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        result = tracker.track_mask(frame)
        if result is not None:
            mask = result.mask

        target = mask_center(mask)
        height, width = frame.shape[:2]
        if target is not None:
            desired_offset = np.array([width / 2, height / 2], dtype=np.float32) - target
            next_offset = LOCK_SMOOTHING * smoothed_offset + (1.0 - LOCK_SMOOTHING) * desired_offset
            smoothed_offset += np.clip(next_offset - smoothed_offset, -MAX_STEP, MAX_STEP)

        now = time.perf_counter()
        instant_fps = 1.0 / max(now - last_time, 1e-6)
        display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
        last_time = now

        raw = frame.copy()
        draw_crosshair(raw, (255, 255, 255))

        mask_view = draw_mask_on_image(frame, mask, color=(0, 255, 0), alpha=0.35)
        draw_bbox(mask_view, mask, (0, 255, 255))
        status = "tracking" if result is not None else "holding last mask"
        cv2.putText(mask_view, f"{status} FPS {display_fps:.1f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        error_view = mask_view.copy()
        draw_crosshair(error_view, (255, 255, 255))
        if target is not None:
            target_i = tuple(np.round(target).astype(int))
            center_i = (width // 2, height // 2)
            cv2.circle(error_view, target_i, 5, (0, 0, 255), -1)
            cv2.line(error_view, target_i, center_i, (0, 0, 255), 2)

        centered = centered_view(frame, mask, smoothed_offset)
        cv2.imshow(WINDOW, make_grid(raw, mask_view, error_view, centered))

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("r"):
            frame, mask, tracker = initialize_target(cap, segmentor)
            smoothed_offset[:] = 0
            display_fps = None
            last_time = time.perf_counter()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

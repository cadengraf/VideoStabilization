"""Track on object-stabilized frames from a live point selection."""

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

from ui.render import render_tracking_frame
from ui.video_io import LatestFrameReader, open_video, resize_frame, resolve_video_source, should_use_latest_frame_reader
from utils.config_loader import load_yaml_config, normalize_tracking_config, resolve_config_path
from utils.draw_mask import draw_mask_on_image
from utils.opencv_env import configure_opencv_qt_fonts

from sam_track_center import (
    DEFAULT_VIEW_CONFIG,
    build_frame_transform,
    build_tracker,
    centered_view,
    center_warp_matrix,
    draw_center_error,
    draw_crosshair,
    fit_panel,
    label,
    mask_center,
    merge_config,
    source_effective_fps,
    update_center_offset,
)


WINDOW = "SAM track object-stabilized input"
JETSON_VIEW_FLAGS = {"--jetson-view", "--jetson"}


configure_opencv_qt_fonts()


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
    os.environ["SEG_TRACKING_VIDEO_BACKEND"] = config["runtime"].get("video_backend", "opencv")
    return config


def parse_local_args(argv):
    """Split local display flags from config-loader arguments."""
    config_args = []
    jetson_view = False
    for arg in argv:
        if arg in JETSON_VIEW_FLAGS:
            jetson_view = True
        else:
            config_args.append(arg)
    return config_args, jetson_view


def read_prompt_frame(source, max_dim, frame_transform=None):
    """Read one still prompt frame with plain OpenCV."""
    _resolved_source, capture_arg = resolve_video_source(source)
    capture = cv2.VideoCapture(capture_arg)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open prompt source '{source}'")

    frame = None
    try:
        for _ in range(5):
            ok, candidate = capture.read()
            if ok and candidate is not None:
                frame = candidate
        if frame is None:
            raise RuntimeError(f"Failed to read prompt frame from '{source}'")
    finally:
        capture.release()

    frame = resize_frame(frame, max_dim=max_dim)
    if frame_transform is not None:
        frame = frame_transform(frame)
    return frame


def select_live_point(source, max_dim, frame_transform=None):
    """Select a point directly from the live feed."""
    if should_use_latest_frame_reader(source):
        frame_source = LatestFrameReader(source)
    else:
        _resolved_source, frame_source = open_video(source)

    window_name = "Live Prompt - Click Target"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    state = {"frame": None, "selected_frame": None, "point": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and state["frame"] is not None:
            state["selected_frame"] = state["frame"].copy()
            state["point"] = [x, y]

    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            if state["point"] is None:
                ok, frame = frame_source.read(timeout=0.03) if isinstance(frame_source, LatestFrameReader) else frame_source.read()
            else:
                ok, frame = False, None
            if ok and frame is not None:
                display = resize_frame(frame, max_dim=max_dim)
                if frame_transform is not None:
                    display = frame_transform(display)
                state["frame"] = display.copy()
                preview = display.copy()
                cv2.putText(
                    preview,
                    "Left click target | q/Esc: cancel",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow(window_name, preview)
            elif state["selected_frame"] is not None:
                preview = state["selected_frame"].copy()
                cv2.circle(preview, tuple(state["point"]), 8, (0, 0, 255), -1)
                cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                raise RuntimeError("Prompt selection cancelled.")
            if state["selected_frame"] is not None and state["point"] is not None:
                return state["selected_frame"].copy(), state["point"], None, None
    finally:
        frame_source.release()
        cv2.destroyWindow(window_name)


def resolve_simple_prompt(config, source, frame_transform=None):
    """Resolve configured prompts or select a point from the live feed."""
    prompt_cfg = config["prompt"]
    point = list(prompt_cfg["point"]) if prompt_cfg.get("point") is not None else None
    bbox = list(prompt_cfg["bbox"]) if prompt_cfg.get("bbox") is not None else None
    text_prompt = prompt_cfg.get("text_prompt")
    text_prompt = text_prompt.strip() if isinstance(text_prompt, str) and text_prompt else None
    prompt_count = sum([point is not None, bbox is not None, text_prompt is not None])
    if prompt_count > 1:
        raise ValueError("Config must set only one of prompt.point, prompt.bbox, or prompt.text_prompt.")

    if prompt_count == 0:
        return select_live_point(
            source,
            max_dim=config["tracker"]["image_size"],
            frame_transform=frame_transform,
        )
    prompt_frame = read_prompt_frame(
        source,
        max_dim=config["tracker"]["image_size"],
        frame_transform=frame_transform,
    )
    return prompt_frame, point, bbox, text_prompt


def warp_for_tracking(frame, offset, center_config):
    height, width = frame.shape[:2]
    matrix = center_warp_matrix(offset, width, height, center_config)
    return cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class ObjectMaskStabilizedTransform:
    """Use the last tracked mask to center the next frame before tracking."""

    def __init__(self, config):
        self.base_transform = build_frame_transform(config)
        self.center_config = config["sam_track_center"]["centering"]
        self.offset = np.zeros(2, dtype=np.float32)
        self.has_mask = False

    def __call__(self, frame):
        if self.base_transform is not None:
            frame = self.base_transform(frame)
        if not self.has_mask:
            return frame
        return warp_for_tracking(frame, self.offset, self.center_config)

    def update_from_mask(self, mask, frame_shape):
        target = mask_center(mask)
        self.has_mask = target is not None
        self.offset = update_center_offset(self.offset, target, frame_shape, self.center_config)
        return target


def make_grid(stabilized_input, tracked, error, centered, display_config):
    panels = [
        label(fit_panel(stabilized_input, display_config), "1 object-stabilized input"),
        label(fit_panel(tracked, display_config), "2 VideoMaskTracker mask"),
        label(fit_panel(error, display_config), "3 object center error"),
        label(fit_panel(centered, display_config), "4 centered crop"),
    ]
    return cv2.vconcat([cv2.hconcat(panels[:2]), cv2.hconcat(panels[2:])])


def make_display_frame(stabilized_input, tracked, error, centered, display_config, jetson_view):
    if jetson_view:
        return label(fit_panel(tracked, display_config), "tracked mask")
    return make_grid(stabilized_input, tracked, error, centered, display_config)


def main(argv=None):
    config_args, jetson_view = parse_local_args(sys.argv[1:] if argv is None else argv)
    config = load_config(config_args)
    view_config = config["sam_track_center"]
    center_config = view_config["centering"]
    display_config = view_config["display"]
    source = config["source"]
    object_transform = ObjectMaskStabilizedTransform(config)

    prompt_frame, point, bbox, text_prompt = resolve_simple_prompt(
        config,
        source,
        frame_transform=object_transform,
    )

    effective_fps = source_effective_fps(source)
    tracker = build_tracker(config, effective_fps)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if jetson_view:
        cv2.resizeWindow(WINDOW, int(display_config["panel_width"]), int(display_config["panel_height"]))
    display_offset = np.zeros(2, dtype=np.float32)
    display_fps = None
    last_time = None

    print(f"Tracking source: {source}")
    print(f"Video backend: {config['runtime']['video_backend']}")
    print("Tracking path: live point select, object-stabilized tracker input")
    print("Object stabilization: last tracked mask centers the next tracker input")
    print(f"Camera calibration: {'on' if object_transform.base_transform else 'off'}")
    print(f"Jetson view: {'on' if jetson_view else 'off'}")
    print("Press q or Esc to quit.")

    try:
        for tracked in tracker.track(
            source,
            point=point,
            bbox=bbox,
            text_prompt=text_prompt,
            initial_frame=prompt_frame,
            initial_fps=effective_fps,
            frame_transform=object_transform,
        ):
            now = time.perf_counter()
            if last_time is not None:
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
            last_time = now

            frame = tracked["frame"]
            mask = tracked["mask"]
            target = object_transform.update_from_mask(mask, frame.shape)
            display_offset = update_center_offset(display_offset, target, frame.shape, center_config)

            stabilized_input = frame.copy()
            draw_crosshair(stabilized_input, (255, 255, 255))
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
            error_view = draw_mask_on_image(frame, mask, color=(0, 255, 0), alpha=0.35)
            draw_center_error(error_view, target)
            centered = centered_view(frame, mask, display_offset, center_config)

            cv2.imshow(
                WINDOW,
                make_display_frame(
                    stabilized_input,
                    tracked_view,
                    error_view,
                    centered,
                    display_config,
                    jetson_view,
                ),
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

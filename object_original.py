"""Track on video that is stabilized from the tracked object mask."""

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

from ui.prompt_resolution import resolve_prompt
from ui.render import render_tracking_frame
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
    return config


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

    def __call__(self, frame):
        if self.base_transform is not None:
            frame = self.base_transform(frame)
        return warp_for_tracking(frame, self.offset, self.center_config)

    def update_from_mask(self, mask, frame_shape):
        target = mask_center(mask)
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


def main(argv=None):
    config = load_config(sys.argv[1:] if argv is None else argv)
    view_config = config["sam_track_center"]
    center_config = view_config["centering"]
    display_config = view_config["display"]
    source = config["source"]
    effective_fps = source_effective_fps(source)
    tracker = build_tracker(config, effective_fps)
    object_transform = ObjectMaskStabilizedTransform(config)

    prompt_frame, point, bbox, text_prompt = resolve_prompt(
        config,
        source,
        prewarm=tracker.prepare_first_frame,
        frame_transform=object_transform,
    )

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    display_offset = np.zeros(2, dtype=np.float32)
    display_fps = None
    last_time = None

    print(f"Tracking source: {source}")
    print("Tracking path: VideoMaskTracker.track() on object-mask-stabilized frames")
    print("Object stabilization: last tracked mask centers the next tracker input")
    print(f"Camera calibration: {'on' if object_transform.base_transform else 'off'}")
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

            cv2.imshow(WINDOW, make_grid(stabilized_input, tracked_view, error_view, centered, display_config))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()




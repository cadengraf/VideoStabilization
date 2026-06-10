"""Track on object-stabilized frames from a live point selection."""

from pathlib import Path
import os
import select
import sys
import termios
import time
import tty

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
SEG_TRACKING_DIR = ROOT_DIR / "seg_tracking"
SRC_DIR = SEG_TRACKING_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ui.render import render_tracking_frame
from ui.track_endpoint import TrackEndpointPublisher
from ui.video_io import create_video_writer
from ui.prompt_resolution import resolve_prompt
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


def object_runtime_config(config):
    return merge_config(
        {
            "jetson_view": False,
            "no_display": False,
            "status_interval_seconds": 2.0,
            "track_endpoint": None,
        },
        config["runtime"].get("object_tracking", {}),
    )


def load_config(argv):
    config_path = resolve_config_path(SEG_TRACKING_DIR, argv=argv)
    loaded_config = load_yaml_config(config_path)
    config = normalize_tracking_config(SEG_TRACKING_DIR, loaded_config)
    config["sam_track_center"] = merge_config(DEFAULT_VIEW_CONFIG, loaded_config.get("sam_track_center", {}))
    loaded_output = loaded_config.get("output") if isinstance(loaded_config.get("output"), dict) else {}
    if "enabled" not in loaded_output:
        config["output"]["enabled"] = False
    model_path = Path(config["fastsam_model"]).expanduser()
    if not model_path.is_absolute():
        model_path = SEG_TRACKING_DIR / model_path
    config["fastsam_model"] = str(model_path.resolve())
    os.environ["SEG_TRACKING_VIDEO_BACKEND"] = config["runtime"].get("video_backend", "opencv")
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
    """Apply fixed camera transforms; keep object-centering out of tracker feedback."""

    def __init__(self, config):
        self.base_transform = build_frame_transform(config)
        self.center_config = config["sam_track_center"]["centering"]
        self.offset = np.zeros(2, dtype=np.float32)
        self.has_mask = False

    def __call__(self, frame):
        if self.base_transform is not None:
            frame = self.base_transform(frame)
        return frame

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


def close_prompt_windows():
    """Force-close any prompt UI windows before entering headless tracking."""
    cv2.destroyAllWindows()
    cv2.waitKey(1)


def print_tracking_status(tracked, tracking_fps, recent_tracking_fps, recovery_mode, output_path=None):
    reid_score = tracked.get("reid_score")
    reid_text = "-" if reid_score is None else f"{float(reid_score):.3f}"
    output_text = "off" if output_path is None else str(output_path)
    print(
        "tracking: "
        f"frame={tracked['frame_index']} "
        f"fps={tracking_fps or 0.0:.1f} "
        f"recent_fps={recent_tracking_fps or 0.0:.1f} "
        f"mode={recovery_mode} "
        f"missed={tracked['missed_frames']} "
        f"reid={reid_text} "
        f"output={output_text}",
        flush=True,
    )


def make_tracking_render(
    frame,
    mask,
    tracked,
    target,
    object_offset,
    display_offset,
    center_config,
    display_config,
    config,
    display_fps,
    recovery_mode,
    jetson_view,
):
    stabilized_input = warp_for_tracking(frame, object_offset, center_config)
    draw_crosshair(stabilized_input, (255, 255, 255))
    tracked_view = render_tracking_frame(
        frame,
        mask,
        tracked["bbox"],
        tracked["frame_index"],
        tracked["missed_frames"],
        reid_score=tracked.get("reid_score"),
        recovery_mode=recovery_mode,
        fps=display_fps,
        draw_mask=config["runtime"]["draw_masks"],
        draw_bbox=True,
    )
    error_view = draw_mask_on_image(frame, mask, color=(0, 255, 0), alpha=0.35)
    draw_center_error(error_view, target)
    centered = centered_view(frame, mask, display_offset, center_config)
    return make_display_frame(stabilized_input, tracked_view, error_view, centered, display_config, jetson_view)


class TerminalKeyReader:
    """Non-blocking single-key reader for headless terminal control."""

    def __init__(self, enabled=True):
        self.enabled = bool(enabled) and sys.stdin.isatty()
        self.fd = None
        self.original_attrs = None

    def __enter__(self):
        if self.enabled:
            self.fd = sys.stdin.fileno()
            self.original_attrs = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        if self.enabled and self.original_attrs is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.original_attrs)

    def read_key(self):
        if not self.enabled:
            return None
        readable, _writable, _errors = select.select([sys.stdin], [], [], 0)
        if not readable:
            return None
        return sys.stdin.read(1)


def main(argv=None):
    config = load_config(sys.argv[1:] if argv is None else argv)
    object_runtime = object_runtime_config(config)
    if config["runtime"].get("capture_fps_report", False):
        os.environ["SEG_TRACKING_CAPTURE_FPS_REPORT"] = "1"

    view_config = config["sam_track_center"]
    center_config = view_config["centering"]
    display_config = view_config["display"]
    source = config["source"]
    jetson_view = bool(object_runtime["jetson_view"])
    no_display = bool(object_runtime["no_display"])
    save_output = bool(config["output"]["enabled"])
    output_dir = Path(config["output"]["dir"]).expanduser().resolve()
    output_path = output_dir / config["output"]["name"]
    if save_output:
        output_dir.mkdir(parents=True, exist_ok=True)
    object_transform = ObjectMaskStabilizedTransform(config)

    effective_fps = source_effective_fps(source)
    tracker = build_tracker(config, effective_fps)
    prompt_frame, point, bbox, text_prompt = resolve_prompt(
        config,
        source,
        prewarm=tracker.prepare_first_frame,
        frame_transform=object_transform,
    )
    if no_display:
        close_prompt_windows()

    if not no_display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if jetson_view:
            cv2.resizeWindow(WINDOW, int(display_config["panel_width"]), int(display_config["panel_height"]))
    display_offset = np.zeros(2, dtype=np.float32)
    display_fps = None
    last_time = None
    last_recovery_mode = None
    last_status_time = None
    last_status_frame = None
    last_recent_tracking_fps = None
    writer = None
    endpoint_publisher = None
    track_endpoint = object_runtime.get("track_endpoint")
    if track_endpoint:
        endpoint_publisher = TrackEndpointPublisher(str(track_endpoint), source)
        endpoint_publisher.start()

    print(f"Tracking source: {source}")
    print(f"Video backend: {config['runtime']['video_backend']}")
    print("Tracking path: live point select, object-stabilized tracker input")
    print("Object stabilization: last tracked mask centers the next tracker input")
    print(f"Camera calibration: {'on' if object_transform.base_transform else 'off'}")
    print(f"Jetson view: {'on' if jetson_view else 'off'}")
    print(f"Display: {'off' if no_display else 'on'}")
    print(f"Output: {output_path if save_output else 'off'}")
    if endpoint_publisher is not None:
        print(f"Track endpoint: {endpoint_publisher.url}")
    print("Press q or Esc to quit.")
    status_interval = max(0.0, float(object_runtime["status_interval_seconds"]))

    try:
        with TerminalKeyReader(enabled=no_display) as terminal_keys:
            for tracked in tracker.track(
                source,
                point=point,
                bbox=bbox,
                text_prompt=text_prompt,
                initial_frame=prompt_frame,
                initial_fps=effective_fps,
                frame_transform=object_transform,
            ):
                key = terminal_keys.read_key()
                if key in ("q", "\x1b"):
                    print("Stopped by user.", flush=True)
                    break

                now = time.perf_counter()
                if last_time is not None:
                    instant_fps = 1.0 / max(now - last_time, 1e-6)
                    display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
                last_time = now

                frame = tracked["frame"]
                mask = tracked["mask"]
                recovery_mode = tracked.get("recovery_mode", "local")
                if recovery_mode != last_recovery_mode:
                    print(f"Tracking mode: {recovery_mode}, missed={tracked['missed_frames']}")
                    last_recovery_mode = recovery_mode
                if status_interval > 0 and (last_status_time is None or now - last_status_time >= status_interval):
                    recent_tracking_fps = None
                    if last_status_time is not None and last_status_frame is not None:
                        elapsed = max(now - last_status_time, 1e-6)
                        recent_tracking_fps = (tracked["frame_index"] - last_status_frame) / elapsed
                    last_recent_tracking_fps = recent_tracking_fps
                    print_tracking_status(
                        tracked,
                        display_fps,
                        recent_tracking_fps,
                        recovery_mode,
                        output_path=output_path if save_output else None,
                    )
                    last_status_time = now
                    last_status_frame = tracked["frame_index"]
                if endpoint_publisher is not None:
                    endpoint_publisher.publish(tracked, display_fps, last_recent_tracking_fps)
                target = object_transform.update_from_mask(mask, frame.shape)
                display_offset = update_center_offset(display_offset, target, frame.shape, center_config)

                show_display = not no_display
                if not save_output and not show_display:
                    continue

                rendered = make_tracking_render(
                    frame,
                    mask,
                    tracked,
                    target,
                    object_transform.offset,
                    display_offset,
                    center_config,
                    display_config,
                    config,
                    display_fps,
                    recovery_mode,
                    jetson_view,
                )

                if save_output:
                    if writer is None:
                        writer = create_video_writer(output_path, tracked.get("fps"), rendered.shape)
                    writer.write(rendered)

                if show_display:
                    cv2.imshow(WINDOW, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
    except KeyboardInterrupt:
        print("Stopped by Ctrl-C.", flush=True)
    finally:
        if writer is not None:
            writer.release()
        if endpoint_publisher is not None:
            endpoint_publisher.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

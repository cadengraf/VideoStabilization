"""YAML-configured entrypoint for single-object mask tracking over videos and streams."""

from datetime import datetime
from pathlib import Path
import os
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT_DIR = Path(__file__).resolve().parent
SEG_TRACKING_DIR = ROOT_DIR / "seg_tracking"
SRC_DIR = SEG_TRACKING_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.opencv_env import configure_opencv_qt_fonts

configure_opencv_qt_fonts()

import cv2

from camera_tools import CameraDewarper
from tracking import VideoMaskTracker
from ui.prompt_resolution import resolve_prompt
from ui.render import render_tracking_frame
from ui.runtime_console import TrackingRuntimeConsole
from ui.video_io import create_video_writer, open_video
from utils.config_loader import load_yaml_config, normalize_tracking_config, resolve_config_path
from utils.debug_logging import build_tracking_debug_record, write_debug_record
from utils.draw_mask import save_mask_outputs


def build_tracker(config, effective_fps):
    """Construct the tracker from normalized YAML config."""
    return VideoMaskTracker.from_config_dict(config, effective_fps=effective_fps)


def build_frame_transform(config):
    """Construct an optional frame transform applied before prompt, tracking, and ReID."""
    camera_name = config.get("camera_name")
    if camera_name is None:
        return None
    camera_name = str(camera_name).strip()
    if not camera_name:
        return None
    dewarper = CameraDewarper(camera_name, calibration_dir=ROOT_DIR / "callibration_matrices")
    return dewarper.dewarp


def run_tracking_session(config):
    """Run the interactive tracking loop and write the rendered output video."""
    source = config["source"]
    save_output = bool(config["output"]["enabled"])
    output_dir = Path(config["output"]["dir"]).expanduser().resolve()
    output_path = output_dir / config["output"]["name"]
    if save_output:
        output_dir.mkdir(parents=True, exist_ok=True)

    debug_log_path = None
    if save_output and config["runtime"]["debug_tracking"]:
        debug_log_dir = Path(config["runtime"]["debug_log_dir"]).expanduser().resolve()
        debug_log_dir.mkdir(parents=True, exist_ok=True)
        debug_log_path = debug_log_dir / f"tracking_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    _source_for_fps, fps_capture = open_video(source)
    try:
        source_fps = fps_capture.get(cv2.CAP_PROP_FPS)
    finally:
        fps_capture.release()
    effective_fps = float(source_fps) if source_fps and source_fps > 0 else 30.0
    tracker = build_tracker(config, effective_fps)
    frame_transform = build_frame_transform(config)
    prompt_frame, point, bbox, text_prompt = resolve_prompt(
        config,
        source,
        prewarm=tracker.prepare_first_frame,
        frame_transform=frame_transform,
    )
    runtime_console = TrackingRuntimeConsole(
        source=source,
        output_path=output_path if save_output else "-",
        config=config,
        startup_status=tracker.runtime_status(probe_reid=True),
    )

    writer = None
    debug_log_handle = None
    frame_path = None if not save_output else output_dir / "first_frame.png"
    mask_path = None if not save_output else output_dir / "first_frame_mask.png"
    overlay_path = None if not save_output else output_dir / "first_frame_mask_overlay.png"
    draw_masks = bool(config["runtime"]["draw_masks"])
    draw_bboxes = bool(config["runtime"]["draw_bboxes"])
    preview_window = "Tracked Object"
    cv2.namedWindow(preview_window, cv2.WINDOW_NORMAL)
    last_time = None
    display_fps = None

    try:
        runtime_console.start()
        if debug_log_path is not None:
            debug_log_handle = debug_log_path.open("w", encoding="utf-8")
            write_debug_record(
                debug_log_handle,
                {
                    "event": "session_start",
                    "source": str(source),
                    "output_video": str(output_path),
                    "config": config,
                    "tracker_runtime_status": tracker.runtime_status(probe_reid=True),
                },
            )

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
                if display_fps is None:
                    display_fps = instant_fps
                else:
                    display_fps = (0.85 * display_fps) + (0.15 * instant_fps)
            last_time = now

            frame = tracked["frame"]
            mask = tracked["mask"]
            tracked_bbox = tracked["bbox"]
            frame_index = tracked["frame_index"]
            missed_frames = tracked["missed_frames"]
            reid_score = tracked.get("reid_score")
            recovery_mode = tracked.get("recovery_mode", "local")
            debug_info = tracked.get("debug")

            if save_output and writer is None:
                fps = tracked.get("fps")
                writer = create_video_writer(output_path, fps, frame.shape)
                cv2.imwrite(str(frame_path), frame)
                if draw_masks:
                    save_mask_outputs(frame, mask, mask_path, overlay_path)
                else:
                    cv2.imwrite(str(mask_path), (mask > 0).astype("uint8") * 255)
                    overlay_path = None

            rendered = render_tracking_frame(
                frame,
                mask,
                tracked_bbox,
                frame_index,
                missed_frames,
                reid_score=reid_score,
                recovery_mode=recovery_mode,
                fps=display_fps,
                draw_mask=draw_masks,
                draw_bbox=draw_bboxes,
            )
            runtime_console.update(tracked, display_fps=display_fps)
            if writer is not None:
                writer.write(rendered)
            cv2.imshow(preview_window, rendered)

            if debug_log_handle is not None and debug_info:
                write_debug_record(
                    debug_log_handle,
                    build_tracking_debug_record(
                        source=source,
                        frame_index=frame_index,
                        recovery_mode=recovery_mode,
                        missed_frames=missed_frames,
                        reid_score=reid_score,
                        display_fps=display_fps,
                        tracked_bbox=tracked_bbox,
                        debug_info=debug_info,
                    ),
                )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                runtime_console.log("Stopped early at user request.", style="yellow")
                break
    finally:
        runtime_console.stop()
        if writer is not None:
            writer.release()
        if debug_log_handle is not None:
            write_debug_record(debug_log_handle, {"event": "session_end"})
            debug_log_handle.close()
        cv2.destroyAllWindows()

    runtime_console.print_summary(
        frame_path=frame_path,
        mask_path=mask_path,
        overlay_path=overlay_path,
        output_path=output_path if save_output else None,
        debug_log_path=debug_log_path,
    )


def main(argv=None):
    """Load YAML config and run the tracking session."""
    config_path = resolve_config_path(SEG_TRACKING_DIR, argv=argv)
    loaded_config = load_yaml_config(config_path)
    config = normalize_tracking_config(SEG_TRACKING_DIR, loaded_config)
    run_tracking_session(config)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import platform
import sys
from collections import deque
from pathlib import Path
from time import monotonic, perf_counter
from typing import Optional

import cv2
import numpy as np
import yaml

from .api import Stabilizer, profile_path
from .capture import (
    capture_fourcc,
    has_gstreamer,
    lock_camera_focus,
    make_reader,
    open_capture,
    open_writer,
)
from .config import DEFAULT_PROFILE, config_dict, load_config, validate_config
from .causal_global_stabilization.transform_geometry import centered_params, matrix_from_centered_params


DEFAULT_CONFIG = profile_path(DEFAULT_PROFILE)

METRIC_FIELDS = [
    "frame",
    "source_sequence",
    "dropped_since_previous",
    "source_timestamp_s",
    "dt_s",
    "end_to_end_ms",
    "read_ms",
    "motion_ms",
    "resize_ms",
    "feature_detection_ms",
    "feature_tracking_ms",
    "model_fit_ms",
    "tracking_model_ms",
    "learned_extraction_ms",
    "learned_matching_ms",
    "phase_ms",
    "filter_ms",
    "crop_ms",
    "risk_ms",
    "warp_ms",
    "preview_ms",
    "fps",
    "motion_method",
    "high_resolution_retry",
    "motion_accepted",
    "confidence",
    "tracks",
    "classical_tracks",
    "learned_tracks",
    "learned_used",
    "inliers",
    "inlier_ratio",
    "spatial_coverage",
    "reprojection_error",
    "fb_error",
    "phase_response",
    "scene_cut",
    "state_reset",
    "raw_x",
    "raw_y",
    "raw_angle_rad",
    "smooth_x",
    "smooth_y",
    "smooth_angle_rad",
    "output_x",
    "output_y",
    "output_angle_rad",
    "correction_x",
    "correction_y",
    "correction_angle_rad",
    "rotation_intent",
    "correction_fraction",
    "uniform_fraction",
    "rotation_fraction",
    "translation_fraction",
    "turn_speed_dps",
    "turn_score",
    "crop_pressure",
    "gate_retention",
    "risk_active",
    "risk_score",
    "risk_retention",
    "risk_raw_acceleration_px",
    "risk_corrected_acceleration_px",
    "zoom",
    "valid_pixel_ratio",
    "temporal_fill_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-delay video stabilization.",
        epilog=(
            "examples:\n"
            "  jetsonstab examples/running.mp4                      stabilize with InstantStab (default)\n"
            "  jetsonstab my_video.mp4 --profile jetson         8% crop instead of black borders\n"
            "  jetsonstab my_video.mp4 --profile all                every profile + one comparison grid\n"
            "  jetsonstab 0                                         live webcam preview\n"
            "  jetsonstab --list-profiles"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "video", nargs="?",
        help="video file, or a camera index / device / stream URL for live preview",
    )
    parser.add_argument(
        "--profile", default=None,
        help=f"profile name, comma-separated names, or 'all' (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument("--outdir", default="outputs", help="where videos are written (default: outputs/)")
    parser.add_argument(
        "--compare", action=argparse.BooleanOptionalAction, default=True,
        help="also write labelled side-by-side videos (default: on)",
    )
    parser.add_argument("--show", action="store_true", help="show a live window while processing a file")
    parser.add_argument("--list-profiles", action="store_true", help="print the profiles and exit")
    parser.add_argument("--config", default=None, help="advanced: full YAML config (see config.yaml)")
    parser.add_argument("--source", help="camera index, device, stream, or video file")
    parser.add_argument("--backend")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--fourcc")
    parser.add_argument("--output")
    parser.add_argument("--metrics")
    parser.add_argument("--zoom", type=float, help="minimum/fixed crop zoom")
    parser.add_argument(
        "--adaptive-crop",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--side-by-side",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument(
        "--dump-effective-config",
        action="store_true",
        help="print the merged config and exit",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="print OpenCV/deployment capabilities and exit",
    )
    return parser.parse_args()


def apply_overrides(config, args: argparse.Namespace) -> None:
    if args.source is not None:
        config.capture.source = args.source
    if args.backend is not None:
        config.capture.backend = args.backend
    if args.width is not None:
        config.capture.width = args.width
    if args.height is not None:
        config.capture.height = args.height
    if args.fps is not None:
        config.capture.fps = args.fps
    if args.fourcc is not None:
        config.capture.fourcc = args.fourcc
    if args.output is not None:
        config.runtime.output = args.output
    if args.metrics is not None:
        config.runtime.metrics_csv = args.metrics
    if args.zoom is not None:
        config.crop.min_zoom = args.zoom
        if config.crop.max_zoom < args.zoom:
            config.crop.max_zoom = args.zoom
    if args.adaptive_crop is not None:
        config.crop.adaptive = args.adaptive_crop
    if args.preview is not None:
        config.runtime.preview = args.preview
    if args.side_by_side is not None:
        config.runtime.side_by_side = args.side_by_side
    if args.max_frames is not None:
        config.runtime.max_frames = args.max_frames
    validate_config(config)


def print_diagnostics() -> None:
    build = cv2.getBuildInformation()
    gui = _build_value(build, "GUI")
    parallel = _build_value(build, "Parallel framework")
    print(f"Python: {platform.python_version()} ({platform.machine()})")
    print(f"OpenCV: {cv2.__version__}")
    print(f"OpenCV GUI: {gui}")
    print(f"OpenCV parallel framework: {parallel}")
    print(f"OpenCV GStreamer: {'YES' if has_gstreamer() else 'NO'}")
    cuda_devices = 0
    if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
        cuda_devices = cv2.cuda.getCudaEnabledDeviceCount()
    print(f"OpenCV CUDA devices: {cuda_devices}")
    release = Path("/etc/nv_tegra_release")
    if release.is_file():
        print(f"Jetson release: {release.read_text(encoding='utf-8').strip()}")
    else:
        print("Jetson release: not detected")
    if not has_gstreamer():
        print(
            "NOTE: pip OpenCV wheels normally omit GStreamer. Use JetPack's system "
            "OpenCV on Jetson for NVIDIA camera/encoder pipelines."
        )


def _build_value(build: str, key: str) -> str:
    for line in build.splitlines():
        if line.strip().startswith(f"{key}:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def label(frame: np.ndarray, text: str) -> np.ndarray:
    result = frame.copy()
    cv2.putText(
        result,
        text,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return result


def resize_preview(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame
    size = (
        max(1, round(frame.shape[1] * scale)),
        max(1, round(frame.shape[0] * scale)),
    )
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def metric_row(
    frame_index,
    sequence,
    dropped,
    timestamp,
    dt,
    latency_ms,
    read_ms,
    preview_ms,
    fps,
    result,
):
    correction = centered_params(
        result.correction,
        (result.frame.shape[1], result.frame.shape[0]),
    )
    frame_size = (result.frame.shape[1], result.frame.shape[0])
    raw_path = matrix_from_centered_params(result.raw_pose, frame_size)
    output_pose = centered_params(result.correction @ raw_path, frame_size)
    motion = result.motion
    return {
        "frame": frame_index,
        "source_sequence": sequence,
        "dropped_since_previous": dropped,
        "source_timestamp_s": f"{timestamp:.6f}",
        "dt_s": f"{dt:.6f}",
        "end_to_end_ms": f"{latency_ms:.3f}",
        "read_ms": f"{read_ms:.3f}",
        "motion_ms": f"{result.motion_ms:.3f}",
        "resize_ms": f"{result.resize_ms:.3f}",
        "feature_detection_ms": f"{motion.feature_detection_ms:.3f}",
        "feature_tracking_ms": f"{motion.feature_tracking_ms:.3f}",
        "model_fit_ms": f"{motion.model_fit_ms:.3f}",
        "tracking_model_ms": f"{motion.tracking_model_ms:.3f}",
        "learned_extraction_ms": f"{motion.learned_extraction_ms:.3f}",
        "learned_matching_ms": f"{motion.learned_matching_ms:.3f}",
        "phase_ms": f"{motion.phase_ms:.3f}",
        "filter_ms": f"{result.filter_ms:.3f}",
        "crop_ms": f"{result.crop_ms:.3f}",
        "risk_ms": f"{result.risk_ms:.3f}",
        "warp_ms": f"{result.warp_ms:.3f}",
        "preview_ms": f"{preview_ms:.3f}",
        "fps": f"{fps:.3f}",
        "motion_method": motion.method,
        "high_resolution_retry": int(result.high_resolution_retry),
        "motion_accepted": int(motion.accepted),
        "confidence": f"{motion.confidence:.5f}",
        "tracks": motion.tracks,
        "classical_tracks": motion.classical_tracks,
        "learned_tracks": motion.learned_tracks,
        "learned_used": int(motion.learned_used),
        "inliers": motion.inliers,
        "inlier_ratio": f"{motion.inlier_ratio:.5f}",
        "spatial_coverage": f"{motion.coverage:.5f}",
        "reprojection_error": f"{motion.reprojection_error:.5f}",
        "fb_error": f"{motion.fb_error:.5f}",
        "phase_response": f"{motion.phase_response:.5f}",
        "scene_cut": int(motion.scene_cut),
        "state_reset": int(result.reset),
        "raw_x": f"{result.raw_pose[0]:.5f}",
        "raw_y": f"{result.raw_pose[1]:.5f}",
        "raw_angle_rad": f"{result.raw_pose[2]:.7f}",
        "smooth_x": f"{result.smooth_pose[0]:.5f}",
        "smooth_y": f"{result.smooth_pose[1]:.5f}",
        "smooth_angle_rad": f"{result.smooth_pose[2]:.7f}",
        "output_x": f"{output_pose[0]:.5f}",
        "output_y": f"{output_pose[1]:.5f}",
        "output_angle_rad": f"{output_pose[2]:.7f}",
        "correction_x": f"{correction[0]:.5f}",
        "correction_y": f"{correction[1]:.5f}",
        "correction_angle_rad": f"{correction[2]:.7f}",
        "rotation_intent": f"{result.rotation_intent:.5f}",
        "correction_fraction": f"{result.correction_fraction:.5f}",
        "uniform_fraction": f"{result.uniform_fraction:.5f}",
        "rotation_fraction": f"{result.rotation_fraction:.5f}",
        "translation_fraction": f"{result.translation_fraction:.5f}",
        "turn_speed_dps": f"{result.turn_speed_dps:.5f}",
        "turn_score": f"{result.turn_score:.5f}",
        "crop_pressure": f"{result.crop_pressure:.5f}",
        "gate_retention": f"{result.gate_retention:.5f}",
        "risk_active": int(result.risk_active),
        "risk_score": f"{result.risk_score:.5f}",
        "risk_retention": f"{result.risk_retention:.5f}",
        "risk_raw_acceleration_px": f"{result.risk_raw_acceleration_px:.5f}",
        "risk_corrected_acceleration_px": f"{result.risk_corrected_acceleration_px:.5f}",
        "zoom": f"{result.zoom:.6f}",
        "valid_pixel_ratio": f"{result.valid_ratio:.6f}",
        "temporal_fill_ratio": f"{result.fill_ratio:.6f}",
    }


def run(config) -> None:
    cv2.setNumThreads(config.runtime.cv_threads)
    capture, backend = open_capture(config.capture)
    autofocus_locked = bool(
        backend != "file"
        and config.capture.lock_autofocus
        and lock_camera_focus(capture)
    )
    reader = make_reader(capture, config.capture, backend)
    metrics_file: Optional[object] = None
    metrics_writer = None
    writer = None
    pair_writer = None
    try:
        ok, first, first_timestamp, first_sequence, first_read_ms = reader.read()
        if not ok or first is None:
            raise RuntimeError("Capture opened but returned no frame")
        height, width = first.shape[:2]
        negotiated_fps = capture.get(cv2.CAP_PROP_FPS) or config.capture.fps
        writer, writer_backend = open_writer(
            config.runtime.output,
            config.runtime,
            width,
            height,
            negotiated_fps,
        )
        pair_writer, _ = open_writer(
            config.runtime.side_by_side_output,
            config.runtime,
            width * 2,
            height,
            negotiated_fps,
        )
        if config.runtime.metrics_csv:
            metrics_path = Path(config.runtime.metrics_csv)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_file = metrics_path.open("w", newline="", encoding="utf-8")
            metrics_writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
            metrics_writer.writeheader()

        actual_width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        actual_height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        print(
            f"Source {config.capture.source!r} via {backend}: "
            f"{actual_width}x{actual_height} @ {negotiated_fps:.2f} FPS, "
            f"fourcc {capture_fourcc(capture)!r}, "
            f"autofocus {'locked' if autofocus_locked else 'unchanged'}"
        )
        if backend != "file" and negotiated_fps < config.capture.fps * 0.90:
            print(
                f"WARNING: camera negotiated {negotiated_fps:.2f} FPS, below "
                f"the requested {config.capture.fps:.2f}. Lower the capture "
                "resolution or select a camera MJPEG mode."
            )
        hybrid_description = (
            f"continuous XFeat-{config.hybrid.top_k}"
            if config.hybrid.enabled
            else "off"
        )
        print(
            f"Estimator {config.motion.estimate_width}x"
            f"{config.motion.estimate_height}, FB={config.motion.fb_check}, "
            f"foreground guard={'on' if config.foreground.enabled else 'off'}"
            f"{'' if not config.foreground.enabled or config.foreground.guard_decisions else ' (decisions off)'}, "
            f"hybrid={hybrid_description}, "
            f"adaptive crop={config.crop.adaptive}, min zoom={config.crop.min_zoom:.3f}"
        )
        if writer is not None:
            print(f"Output {config.runtime.output!r} via {writer_backend}")
        if pair_writer is not None:
            print(f"Side-by-side output {config.runtime.side_by_side_output!r}")
        if metrics_writer is not None:
            print(f"Per-frame metrics: {config.runtime.metrics_csv!r}")
        if config.runtime.preview:
            print("Press q or Esc in the preview window to stop.")

        stabilizer = Stabilizer(config=config)
        print(f"Warp backend: {stabilizer.pipeline.warp_backend}")
        recent_latency = deque(maxlen=300)
        recent_motion = deque(maxlen=300)
        recent_detection = deque(maxlen=300)
        recent_tracking = deque(maxlen=300)
        recent_model_fit = deque(maxlen=300)
        recent_learned_extraction = deque(maxlen=300)
        recent_learned_matching = deque(maxlen=300)
        recent_learned_used = deque(maxlen=300)
        recent_warp = deque(maxlen=300)
        recent_preview = deque(maxlen=300)
        recent_source_timestamps = deque(maxlen=300)
        accepted = 0
        motion_attempts = 0
        total_dropped = 0
        frame_index = 0
        previous_timestamp = first_timestamp - 1.0 / max(negotiated_fps, 1.0)
        previous_sequence = first_sequence - 1
        report_start = monotonic()
        fps_start = perf_counter()
        pending = (first, first_timestamp, first_sequence, first_read_ms)
        held: deque = deque()

        while True:
            if pending is None:
                ok, frame, timestamp, sequence, read_ms = reader.read()
                if not ok or frame is None:
                    break
            else:
                frame, timestamp, sequence, read_ms = pending
                pending = None

            process_start = perf_counter()
            if backend == "file":
                dt = 1.0 / max(negotiated_fps, 1.0)
                metric_timestamp = frame_index * dt
            else:
                dt = max(1e-4, timestamp - previous_timestamp)
                metric_timestamp = timestamp
            dropped = max(0, sequence - previous_sequence - 1)
            total_dropped += dropped
            previous_timestamp = timestamp
            previous_sequence = sequence
            result = stabilizer.process_result(frame, dt)
            # With smoothing lookahead the result belongs to a frame read
            # earlier; report it against that frame's capture data so latency
            # includes the lookahead delay.
            held.append((frame, timestamp, sequence, read_ms, dt, dropped, metric_timestamp))
            if result is None:
                if config.runtime.max_frames and frame_index + len(held) >= config.runtime.max_frames:
                    break
                continue
            frame, timestamp, sequence, read_ms, dt, dropped, metric_timestamp = held.popleft()
            if writer is not None:
                writer.write(result.frame)
            if pair_writer is not None:
                pair_writer.write(cv2.hconcat([label(frame, "original"), label(result.frame, "stabilized")]))

            elapsed = max(perf_counter() - fps_start, 1e-6)
            fps = (frame_index + 1) / elapsed
            status = (
                f"{result.motion.method} conf {result.motion.confidence:.2f} "
                f"zoom {result.zoom:.3f} valid {100.0 * result.valid_ratio:.1f}% "
                f"FPS {fps:.1f}"
            )
            preview_start = perf_counter()
            if config.runtime.preview:
                shown = label(result.frame, f"stabilized | {status}")
                if config.runtime.side_by_side:
                    shown = cv2.hconcat(
                        [
                            label(frame, "raw"),
                            shown,
                        ]
                    )
                shown = resize_preview(shown, config.runtime.preview_scale)
                cv2.imshow("JetsonStab", shown)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            preview_ms = (perf_counter() - preview_start) * 1000.0
            if backend == "file":
                latency_ms = (perf_counter() - process_start) * 1000.0
            else:
                latency_ms = max(0.0, (monotonic() - timestamp) * 1000.0)

            if metrics_writer is not None:
                metrics_writer.writerow(
                    metric_row(
                        frame_index,
                        sequence,
                        dropped,
                        metric_timestamp,
                        dt,
                        latency_ms,
                        read_ms,
                        preview_ms,
                        fps,
                        result,
                    )
                )
            recent_latency.append(latency_ms)
            recent_motion.append(result.motion_ms)
            recent_detection.append(result.motion.feature_detection_ms)
            recent_tracking.append(result.motion.feature_tracking_ms)
            recent_model_fit.append(result.motion.model_fit_ms)
            recent_learned_extraction.append(result.motion.learned_extraction_ms)
            recent_learned_matching.append(result.motion.learned_matching_ms)
            recent_learned_used.append(result.motion.learned_used)
            recent_warp.append(result.warp_ms)
            recent_preview.append(preview_ms)
            recent_source_timestamps.append(timestamp)
            if result.motion.method != "initial":
                motion_attempts += 1
                accepted += int(result.motion.accepted)
            frame_index += 1

            now = monotonic()
            if now - report_start >= config.runtime.report_interval_seconds:
                if backend == "file":
                    source_fps = negotiated_fps
                elif len(recent_source_timestamps) > 1:
                    source_fps = (len(recent_source_timestamps) - 1) / max(
                        recent_source_timestamps[-1] - recent_source_timestamps[0],
                        1e-6,
                    )
                else:
                    source_fps = 0.0
                compute_ms = (
                    np.mean(recent_motion)
                    + np.mean(recent_warp)
                    + np.mean(recent_preview)
                )
                bottleneck = (
                    "camera-limited"
                    if backend != "file"
                    and source_fps < config.capture.fps * 0.90
                    and total_dropped == 0
                    else "processing"
                )
                print(
                    f"FPS {fps:.1f} | source {source_fps:.1f} | {bottleneck} | "
                    f"latency p50/p95 "
                    f"{np.percentile(recent_latency, 50):.1f}/"
                    f"{np.percentile(recent_latency, 95):.1f} ms | "
                    f"compute {compute_ms:.1f} ms | "
                    f"motion {np.mean(recent_motion):.1f} ms | "
                    f"detect {np.mean(recent_detection):.1f} ms | "
                    f"LK {np.mean(recent_tracking):.1f} ms | "
                    f"fit {np.mean(recent_model_fit):.1f} ms | "
                    f"XFeat {np.mean(recent_learned_extraction):.1f}+"
                    f"{np.mean(recent_learned_matching):.1f} ms | "
                    f"learned used {100.0 * np.mean(recent_learned_used):.1f}% | "
                    f"warp {np.mean(recent_warp):.1f} ms | "
                    f"accepted {100.0 * accepted / max(motion_attempts, 1):.1f}% | "
                    f"dropped {total_dropped}"
                )
                report_start = now
            # Count frames read (emitted + held) so lookahead does not read extra.
            if config.runtime.max_frames and frame_index + len(held) >= config.runtime.max_frames:
                break

        # Frames still held by a lookahead buffer at end of stream.
        for result in stabilizer.flush():
            if writer is not None:
                writer.write(result.frame)
            if pair_writer is not None:
                raw = held.popleft()[0] if held else result.frame
                pair_writer.write(cv2.hconcat([label(raw, "original"), label(result.frame, "stabilized")]))
            frame_index += 1
        if frame_index:
            elapsed = max(perf_counter() - fps_start, 1e-6)
            if backend == "file":
                final_source_fps = negotiated_fps
            elif len(recent_source_timestamps) > 1:
                final_source_fps = (len(recent_source_timestamps) - 1) / max(
                    recent_source_timestamps[-1] - recent_source_timestamps[0],
                    1e-6,
                )
            else:
                final_source_fps = 0.0
            print(
                f"Summary: {frame_index} frames, {frame_index / elapsed:.2f} FPS, "
                f"source {final_source_fps:.2f} FPS, "
                f"{100.0 * accepted / max(motion_attempts, 1):.1f}% estimates "
                f"accepted, "
                f"{total_dropped} capture frames dropped"
            )
            print(
                f"Latency p50/p95/p99: "
                f"{np.percentile(recent_latency, 50):.2f}/"
                f"{np.percentile(recent_latency, 95):.2f}/"
                f"{np.percentile(recent_latency, 99):.2f} ms"
            )
            print(
                "Recent motion breakdown mean/p95: "
                f"detect {np.mean(recent_detection):.2f}/"
                f"{np.percentile(recent_detection, 95):.2f} ms | "
                f"LK {np.mean(recent_tracking):.2f}/"
                f"{np.percentile(recent_tracking, 95):.2f} ms | "
                f"fit {np.mean(recent_model_fit):.2f}/"
                f"{np.percentile(recent_model_fit, 95):.2f} ms | "
                f"XFeat extract {np.mean(recent_learned_extraction):.2f}/"
                f"{np.percentile(recent_learned_extraction, 95):.2f} ms | "
                f"match {np.mean(recent_learned_matching):.2f}/"
                f"{np.percentile(recent_learned_matching, 95):.2f} ms | "
                f"used {100.0 * np.mean(recent_learned_used):.1f}%"
            )
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        reader.release()
        if writer is not None:
            writer.release()
        if pair_writer is not None:
            pair_writer.release()
        if metrics_file is not None:
            metrics_file.close()
        if config.runtime.preview:
            cv2.destroyAllWindows()


def _is_file_source(source: str) -> bool:
    return not source.isdigit() and "://" not in source and not source.startswith("/dev/")


def main() -> None:
    args = parse_args()
    if args.diagnose:
        print_diagnostics()
        return
    if args.list_profiles:
        from .quick import available_profiles

        for name in available_profiles():
            print(name)
        return
    if args.video is not None and _is_file_source(args.video) and args.config is None:
        from .quick import run_cli

        raise SystemExit(run_cli(args.video, args.profile or DEFAULT_PROFILE, args.outdir,
                                 args.compare, args.show, args.max_frames or 0))
    if args.video is not None:
        args.source = args.source or args.video
    if args.config is None:
        args.config = str(profile_path(args.profile or DEFAULT_PROFILE))
    elif args.profile is not None:
        raise SystemExit("Use --profile or --config, not both.")
    config = load_config(args.config)
    apply_overrides(config, args)
    if args.dump_effective_config:
        yaml.safe_dump(config_dict(config), sys.stdout, sort_keys=False)
        return
    run(config)


if __name__ == "__main__":
    main()

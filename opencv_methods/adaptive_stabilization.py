import csv
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from opencv_methods.jetson_stabilization import (
    DEFAULT_CONFIG,
    PRESETS,
    add_label,
    capture_fourcc_text,
    clamp_correction,
    detect_features,
    estimate_gray,
    estimate_motion,
    feature_mask,
    open_capture,
    required_zoom_for_correction,
    smooth_trajectory,
    warp_interpolation_flag,
    warp_matrix,
)


CONFIG_FILE = "adaptive_config.yaml"

ADAPTIVE_DEFAULTS = {
    **DEFAULT_CONFIG,
    "threaded_capture": True,
    "quality_report": True,
    "target_fps": 30.0,
    "tune_interval_seconds": 2.0,
    "min_estimate_width": 256,
    "min_estimate_height": 144,
    "max_estimate_width": 640,
    "max_estimate_height": 360,
    "adapt_estimate_resolution": True,
    "adapt_fb_check": True,
    "adapt_warp_interpolation": True,
    "adapt_preview_scale": True,
    "min_preview_scale": 0.35,
    "recover_quality": False,
    "io_bottleneck_read_fraction": 0.70,
    "metrics_csv": "adaptive_metrics.csv",
}

METRIC_FIELDS = [
    "frame",
    "timestamp_s",
    "actual_fps",
    "compute_fps",
    "read_ms",
    "capture_read_ms",
    "motion_ms",
    "warp_ms",
    "preview_ms",
    "estimate_width",
    "estimate_height",
    "fb_check",
    "warp_interpolation",
    "preview_scale",
    "track_count",
    "inlier_count",
    "inlier_ratio",
    "raw_motion_norm",
    "stabilized_motion_norm",
    "shake_reduction_percent",
    "motion_dx",
    "motion_dy",
    "motion_da",
    "correction_dx",
    "correction_dy",
    "correction_da",
    "zoom",
    "decision",
]


def load_config(path):
    config = ADAPTIVE_DEFAULTS.copy()
    config_path = Path(path)
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as config_file:
            user_config = yaml.safe_load(config_file) or {}
        if not isinstance(user_config, dict):
            raise ValueError(f"Config {config_path} must contain a YAML mapping")
        unknown = sorted(set(user_config) - set(config))
        if unknown:
            raise ValueError(f"Unknown config keys in {config_path}: {', '.join(unknown)}")
        config.update(user_config)
    else:
        print(f"Config {str(config_path)!r} not found; using built-in defaults")

    preset = config["preset"]
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose one of {sorted(PRESETS)}")
    for key, value in PRESETS[preset].items():
        if config[key] is None:
            config[key] = value

    if config["warp_interpolation"] not in ("linear", "lanczos"):
        raise ValueError("warp_interpolation must be 'linear' or 'lanczos'")
    return SimpleNamespace(**config)


def open_metrics_writer(path):
    if not path:
        return None, None
    metrics_file = open(path, "w", newline="")
    writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
    writer.writeheader()
    return metrics_file, writer


class ThreadedCapture:
    def __init__(self, cap):
        self.cap = cap
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.read_elapsed = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        while self.running:
            start = time.perf_counter()
            ok, frame = self.cap.read()
            elapsed = time.perf_counter() - start
            with self.condition:
                if ok and frame is not None:
                    self.frame = frame
                    self.sequence += 1
                    self.read_elapsed = elapsed
                else:
                    self.running = False
                self.condition.notify_all()

    def read(self, last_sequence=0):
        start = time.perf_counter()
        with self.condition:
            while self.running and self.sequence <= last_sequence:
                self.condition.wait(timeout=0.5)
            if self.frame is None:
                return False, None, last_sequence, 0.0, time.perf_counter() - start
            return (
                True,
                self.frame.copy(),
                self.sequence,
                self.read_elapsed,
                time.perf_counter() - start,
            )

    def release(self):
        self.running = False
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
        self.cap.release()


class DirectCapture:
    def __init__(self, cap):
        self.cap = cap

    def read(self, last_sequence=0):
        start = time.perf_counter()
        ok, frame = self.cap.read()
        elapsed = time.perf_counter() - start
        return ok, frame, last_sequence + 1, elapsed, elapsed

    def release(self):
        self.cap.release()


class AdaptiveController:
    def __init__(self, args):
        self.args = args
        self.frame_budget_ms = 1000.0 / max(args.target_fps, 1.0)
        self.reset()

    def reset(self):
        self.frames = 0
        self.read_time = 0.0
        self.motion_time = 0.0
        self.warp_time = 0.0
        self.preview_time = 0.0
        self.raw_motion_total = 0.0
        self.stabilized_motion_total = 0.0
        self.quality_frames = 0
        self.window_start = time.perf_counter()
        self.last_decision = "warmup"

    def add_sample(
        self,
        read_elapsed,
        motion_elapsed,
        warp_elapsed,
        preview_elapsed,
        raw_motion_norm=None,
        stabilized_motion_norm=None,
    ):
        self.frames += 1
        self.read_time += read_elapsed
        self.motion_time += motion_elapsed
        self.warp_time += warp_elapsed
        self.preview_time += preview_elapsed
        if raw_motion_norm is not None and stabilized_motion_norm is not None:
            self.raw_motion_total += raw_motion_norm
            self.stabilized_motion_total += stabilized_motion_norm
            self.quality_frames += 1

    def maybe_tune(self):
        now = time.perf_counter()
        if now - self.window_start < self.args.tune_interval_seconds or self.frames == 0:
            return None

        elapsed = now - self.window_start
        actual_fps = self.frames / max(elapsed, 1e-6)
        read_ms = 1000.0 * self.read_time / self.frames
        motion_ms = 1000.0 * self.motion_time / self.frames
        warp_ms = 1000.0 * self.warp_time / self.frames
        preview_ms = 1000.0 * self.preview_time / self.frames
        compute_ms = motion_ms + warp_ms + preview_ms
        compute_fps = 1000.0 / max(compute_ms, 1e-6)
        raw_motion = self.raw_motion_total / max(self.quality_frames, 1)
        stabilized_motion = self.stabilized_motion_total / max(self.quality_frames, 1)
        shake_reduction = 100.0 * (1.0 - (stabilized_motion / max(raw_motion, 1e-6)))
        decision = self.choose_action(actual_fps, read_ms, compute_ms)

        summary = {
            "actual_fps": actual_fps,
            "compute_fps": compute_fps,
            "read_ms": read_ms,
            "motion_ms": motion_ms,
            "warp_ms": warp_ms,
            "preview_ms": preview_ms,
            "raw_motion": raw_motion,
            "stabilized_motion": stabilized_motion,
            "shake_reduction": shake_reduction,
            "decision": decision,
        }
        self.last_decision = decision
        self.reset()
        return summary

    def choose_action(self, actual_fps, read_ms, compute_ms):
        target = self.args.target_fps
        read_bottleneck = read_ms > self.frame_budget_ms * self.args.io_bottleneck_read_fraction
        compute_bottleneck = compute_ms > self.frame_budget_ms * 0.75

        if actual_fps >= target * 0.95:
            if self.args.recover_quality and compute_ms < self.frame_budget_ms * 0.45:
                return self.try_recover_quality()
            return "hold_target_met"

        if read_bottleneck and not compute_bottleneck:
            return "camera_io_bottleneck"

        if self.args.adapt_fb_check and self.args.fb_check:
            self.args.fb_check = False
            return "disabled_fb_check"

        if self.args.adapt_warp_interpolation and self.args.warp_interpolation == "lanczos":
            self.args.warp_interpolation = "linear"
            return "switched_warp_to_linear"

        if self.args.adapt_estimate_resolution:
            old_width = self.args.estimate_width
            old_height = self.args.estimate_height
            self.args.estimate_width = max(self.args.min_estimate_width, round(old_width * 0.75))
            self.args.estimate_height = max(self.args.min_estimate_height, round(old_height * 0.75))
            if (self.args.estimate_width, self.args.estimate_height) != (old_width, old_height):
                return f"lowered_estimate_to_{self.args.estimate_width}x{self.args.estimate_height}"

        if self.args.adapt_preview_scale and self.args.preview_scale > self.args.min_preview_scale:
            self.args.preview_scale = max(self.args.min_preview_scale, self.args.preview_scale * 0.75)
            return f"lowered_preview_scale_to_{self.args.preview_scale:.2f}"

        return "no_more_compute_reductions"

    def try_recover_quality(self):
        if self.args.adapt_estimate_resolution:
            old_width = self.args.estimate_width
            old_height = self.args.estimate_height
            self.args.estimate_width = min(self.args.max_estimate_width, round(old_width * 1.25))
            self.args.estimate_height = min(self.args.max_estimate_height, round(old_height * 1.25))
            if (self.args.estimate_width, self.args.estimate_height) != (old_width, old_height):
                return f"raised_estimate_to_{self.args.estimate_width}x{self.args.estimate_height}"
        return "hold_quality"


def resize_preview(frame, scale):
    if scale == 1.0:
        return frame
    size = (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else CONFIG_FILE
    args = load_config(config_path)
    cap = open_capture(args)
    capture = ThreadedCapture(cap) if args.threaded_capture else DirectCapture(cap)
    last_sequence = 0
    ok, prev, last_sequence, capture_read_elapsed, read_elapsed = capture.read(last_sequence)
    if not ok or prev is None:
        capture.release()
        raise RuntimeError("Capture opened, but no frame was read")

    height, width = prev.shape[:2]
    capture_fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    smoothing_window = max(2, round(capture_fps * args.smoothing_seconds))
    smoothing_sigma = max(1.0, smoothing_window / 2.5)
    trajectory_history = deque([np.zeros(3, dtype=np.float32)], maxlen=smoothing_window)
    metrics_file, metrics_writer = open_metrics_writer(args.metrics_csv)
    writer = None
    if args.write_output:
        writer = cv2.VideoWriter(
            args.output,
            cv2.VideoWriter_fourcc(*"mp4v"),
            capture_fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not write {args.output!r}")

    print(
        f"Opened {args.source!r} with {args.backend}: "
        f"{width}x{height} at {capture_fps:.1f} FPS, fourcc {capture_fourcc_text(cap)!r}"
    )
    print(
        f"Adaptive target {args.target_fps:.1f} FPS, tune interval "
        f"{args.tune_interval_seconds:.1f}s, config {config_path!r}"
    )
    print(f"Threaded capture: {args.threaded_capture}")
    print("Press q or Esc to quit.")

    prev_gray, prev_scale = estimate_gray(prev, args.estimate_width, args.estimate_height)
    initial_mask = feature_mask(prev_gray, args.center_ignore_fraction) if args.background_mask else None
    prev_pts = detect_features(prev_gray, initial_mask)
    trajectory = np.zeros(3, dtype=np.float32)
    controller = AdaptiveController(args)
    display_fps = None
    last_time = time.perf_counter()
    start_time = last_time
    frame_index = 0
    smoothed_zoom = args.zoom
    prev_output_gray = None
    prev_output_scale = None
    quality_args = SimpleNamespace(**vars(args))
    quality_args.fb_check = False
    quality_args.redetect_each_frame = True
    quality_args.background_mask = False

    while True:
        ok, frame, last_sequence, capture_read_elapsed, read_elapsed = capture.read(last_sequence)
        if not ok or frame is None:
            break

        motion_start = time.perf_counter()
        curr_gray, curr_scale = estimate_gray(frame, args.estimate_width, args.estimate_height)
        motion, prev_pts, track_count, inlier_count, _ = estimate_motion(
            prev_gray,
            curr_gray,
            prev_pts,
            min(prev_scale, curr_scale),
            args,
        )
        trajectory += motion
        trajectory_history.append(trajectory.copy())
        correction = clamp_correction(smooth_trajectory(trajectory_history, smoothing_sigma) - trajectory)
        motion_elapsed = time.perf_counter() - motion_start

        if args.adaptive_zoom:
            target_zoom = min(args.max_zoom, max(args.zoom, required_zoom_for_correction(correction, width, height)))
            if target_zoom >= smoothed_zoom:
                smoothed_zoom = target_zoom
            else:
                zoom_smoothing = min(max(args.zoom_smoothing, 0.0), 0.999)
                smoothed_zoom = (zoom_smoothing * smoothed_zoom) + ((1.0 - zoom_smoothing) * target_zoom)
        else:
            smoothed_zoom = args.zoom

        warp_start = time.perf_counter()
        output_frame = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height, smoothed_zoom),
            (width, height),
            flags=warp_interpolation_flag(args.warp_interpolation),
            borderMode=cv2.BORDER_REPLICATE,
        )
        warp_elapsed = time.perf_counter() - warp_start

        if writer is not None:
            writer.write(output_frame)

        raw_motion_norm = float(np.linalg.norm(motion[:2]))
        stabilized_motion_norm = None
        shake_reduction = None
        if args.quality_report:
            curr_output_gray, curr_output_scale = estimate_gray(
                output_frame,
                args.estimate_width,
                args.estimate_height,
            )
            if prev_output_gray is not None:
                stabilized_motion, _, _, _, _ = estimate_motion(
                    prev_output_gray,
                    curr_output_gray,
                    None,
                    min(prev_output_scale, curr_output_scale),
                    quality_args,
                )
                stabilized_motion_norm = float(np.linalg.norm(stabilized_motion[:2]))
                shake_reduction = 100.0 * (
                    1.0 - (stabilized_motion_norm / max(raw_motion_norm, 1e-6))
                )
            prev_output_gray = curr_output_gray
            prev_output_scale = curr_output_scale

        now = time.perf_counter()
        instant_fps = 1.0 / max(now - last_time, 1e-6)
        display_fps = instant_fps if display_fps is None else (0.85 * display_fps) + (0.15 * instant_fps)
        last_time = now

        preview_start = time.perf_counter()
        if args.show_preview:
            label = (
                f"adaptive | FPS {display_fps:.1f} | "
                f"{args.estimate_width}x{args.estimate_height} | {controller.last_decision}"
            )
            preview = resize_preview(add_label(output_frame, label), args.preview_scale)
            cv2.imshow("adaptive stabilization", preview)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        preview_elapsed = time.perf_counter() - preview_start

        controller.add_sample(
            read_elapsed,
            motion_elapsed,
            warp_elapsed,
            preview_elapsed,
            raw_motion_norm,
            stabilized_motion_norm,
        )
        summary = controller.maybe_tune()
        if summary is not None:
            print(
                f"actual FPS {summary['actual_fps']:.1f} | read {summary['read_ms']:.1f} ms | "
                f"compute FPS {summary['compute_fps']:.1f} | motion {summary['motion_ms']:.1f} ms | "
                f"warp {summary['warp_ms']:.1f} ms | preview {summary['preview_ms']:.1f} ms | "
                f"shake {summary['raw_motion']:.2f}->{summary['stabilized_motion']:.2f} px "
                f"({summary['shake_reduction']:.1f}%) | decision {summary['decision']}"
            )

        if metrics_writer is not None:
            compute_elapsed = motion_elapsed + warp_elapsed + preview_elapsed
            inlier_ratio = inlier_count / max(track_count, 1)
            stabilized_motion_value = "" if stabilized_motion_norm is None else f"{stabilized_motion_norm:.4f}"
            shake_reduction_value = "" if shake_reduction is None else f"{shake_reduction:.2f}"
            metrics_writer.writerow(
                {
                    "frame": frame_index,
                    "timestamp_s": f"{now - start_time:.6f}",
                    "actual_fps": f"{display_fps:.3f}",
                    "compute_fps": f"{1.0 / max(compute_elapsed, 1e-6):.3f}",
                    "read_ms": f"{1000.0 * read_elapsed:.3f}",
                    "capture_read_ms": f"{1000.0 * capture_read_elapsed:.3f}",
                    "motion_ms": f"{1000.0 * motion_elapsed:.3f}",
                    "warp_ms": f"{1000.0 * warp_elapsed:.3f}",
                    "preview_ms": f"{1000.0 * preview_elapsed:.3f}",
                    "estimate_width": args.estimate_width,
                    "estimate_height": args.estimate_height,
                    "fb_check": args.fb_check,
                    "warp_interpolation": args.warp_interpolation,
                    "preview_scale": f"{args.preview_scale:.4f}",
                    "track_count": track_count,
                    "inlier_count": inlier_count,
                    "inlier_ratio": f"{inlier_ratio:.4f}",
                    "raw_motion_norm": f"{raw_motion_norm:.4f}",
                    "stabilized_motion_norm": stabilized_motion_value,
                    "shake_reduction_percent": shake_reduction_value,
                    "motion_dx": f"{motion[0]:.4f}",
                    "motion_dy": f"{motion[1]:.4f}",
                    "motion_da": f"{motion[2]:.6f}",
                    "correction_dx": f"{correction[0]:.4f}",
                    "correction_dy": f"{correction[1]:.4f}",
                    "correction_da": f"{correction[2]:.6f}",
                    "zoom": f"{smoothed_zoom:.5f}",
                    "decision": controller.last_decision,
                }
            )

        prev_gray = curr_gray
        prev_scale = curr_scale
        frame_index += 1

    capture.release()
    if writer is not None:
        writer.release()
    if metrics_file is not None:
        metrics_file.close()
    if args.show_preview:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

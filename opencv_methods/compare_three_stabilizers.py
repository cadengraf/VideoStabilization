import csv
import time
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

from opencv_methods.adaptive_stabilization import AdaptiveController, load_config as load_adaptive_config
from opencv_methods.jetson_stabilization import (
    clamp_correction,
    estimate_gray,
    estimate_motion,
    load_config as load_jetson_config,
    open_capture,
    smooth_trajectory,
    warp_interpolation_flag,
    warp_matrix,
)


SOURCE = "/dev/video0"
BACKEND = "raw-opencv"
WIDTH = 640
HEIGHT = 480
FPS = 30
FOURCC = "YUYV"
RECORD_SECONDS = 8.0

WRITE_COMPARISON_VIDEO = True
COMPARISON_VIDEO = "three_stabilizer_compare.mp4"
METRICS_CSV = "three_stabilizer_metrics.csv"


def make_capture_args():
    return SimpleNamespace(
        source=SOURCE,
        backend=BACKEND,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
        fourcc=FOURCC,
        buffer_size=None,
    )


def capture_clip():
    cap = open_capture(make_capture_args())
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {SOURCE!r}")

    frames = []
    deadline = time.perf_counter() + RECORD_SECONDS
    while time.perf_counter() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()

    if len(frames) < 3:
        raise RuntimeError("Not enough frames captured for comparison")
    return frames


def pipeline_args(
    estimate_width,
    estimate_height,
    zoom,
    smoothing_seconds,
    fb_check=False,
    redetect_each_frame=True,
    warp_interpolation="lanczos",
    background_mask=False,
):
    return SimpleNamespace(
        estimate_width=estimate_width,
        estimate_height=estimate_height,
        zoom=zoom,
        smoothing_seconds=smoothing_seconds,
        fb_check=fb_check,
        background_mask=background_mask,
        center_ignore_fraction=0.48,
        fb_error_limit=1.4,
        adaptive_zoom=False,
        max_zoom=1.24,
        zoom_smoothing=0.96,
        redetect_each_frame=redetect_each_frame,
        warp_interpolation=warp_interpolation,
        min_estimate_width=256,
        min_estimate_height=144,
        max_estimate_width=640,
        max_estimate_height=360,
        target_fps=30.0,
        tune_interval_seconds=2.0,
        adapt_estimate_resolution=True,
        adapt_fb_check=True,
        adapt_warp_interpolation=True,
        adapt_preview_scale=False,
        min_preview_scale=0.5,
        recover_quality=False,
        io_bottleneck_read_fraction=0.70,
        preview_scale=0.5,
    )


def args_from_config(config):
    return pipeline_args(
        estimate_width=config.estimate_width,
        estimate_height=config.estimate_height,
        zoom=config.zoom,
        smoothing_seconds=config.smoothing_seconds,
        fb_check=config.fb_check,
        redetect_each_frame=config.redetect_each_frame,
        warp_interpolation=config.warp_interpolation,
        background_mask=config.background_mask,
    )


def estimate_residual(prev_frame, curr_frame, args):
    prev_gray, prev_scale = estimate_gray(prev_frame, args.estimate_width, args.estimate_height)
    curr_gray, curr_scale = estimate_gray(curr_frame, args.estimate_width, args.estimate_height)
    quality_args = SimpleNamespace(**vars(args))
    quality_args.fb_check = False
    quality_args.redetect_each_frame = True
    quality_args.background_mask = False
    motion, _, _, _, _ = estimate_motion(
        prev_gray,
        curr_gray,
        None,
        min(prev_scale, curr_scale),
        quality_args,
    )
    return float(np.linalg.norm(motion[:2]))


def process_frames(frames, args, adaptive=False):
    height, width = frames[0].shape[:2]
    smoothing_window = max(2, round(FPS * args.smoothing_seconds))
    smoothing_sigma = max(1.0, smoothing_window / 2.5)
    trajectory_history = deque([np.zeros(3, dtype=np.float32)], maxlen=smoothing_window)
    prev_gray, prev_scale = estimate_gray(frames[0], args.estimate_width, args.estimate_height)
    prev_pts = None
    trajectory = np.zeros(3, dtype=np.float32)
    outputs = [frames[0].copy()]
    raw_motion = []
    stabilized_motion = []
    track_counts = []
    inlier_counts = []
    decisions = []
    processing_time = 0.0
    controller = AdaptiveController(args) if adaptive else None
    last_report = time.perf_counter()

    for frame_index, frame in enumerate(frames[1:], start=1):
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

        warp_start = time.perf_counter()
        output = cv2.warpAffine(
            frame,
            warp_matrix(correction, width, height, args.zoom),
            (width, height),
            flags=warp_interpolation_flag(args.warp_interpolation),
            borderMode=cv2.BORDER_REPLICATE,
        )
        warp_elapsed = time.perf_counter() - warp_start
        processing_time += motion_elapsed + warp_elapsed

        raw_norm = float(np.linalg.norm(motion[:2]))
        stabilized_norm = estimate_residual(outputs[-1], output, args)
        raw_motion.append(raw_norm)
        stabilized_motion.append(stabilized_norm)
        track_counts.append(track_count)
        inlier_counts.append(inlier_count)
        outputs.append(output)

        if controller is not None:
            controller.add_sample(0.0, motion_elapsed, warp_elapsed, 0.0, raw_norm, stabilized_norm)
            report = controller.maybe_tune()
            if report is not None:
                decisions.append(report["decision"])
                last_report = time.perf_counter()
            elif time.perf_counter() - last_report > args.tune_interval_seconds * 1.5:
                decisions.append(controller.last_decision)
                last_report = time.perf_counter()

        prev_gray = curr_gray
        prev_scale = curr_scale

    process_fps = (len(frames) - 1) / max(processing_time, 1e-6)
    mean_raw = float(np.mean(raw_motion)) if raw_motion else 0.0
    mean_stabilized = float(np.mean(stabilized_motion)) if stabilized_motion else 0.0
    shake_reduction = 100.0 * (1.0 - (mean_stabilized / max(mean_raw, 1e-6)))
    return {
        "outputs": outputs,
        "process_fps": process_fps,
        "mean_raw_motion": mean_raw,
        "mean_stabilized_motion": mean_stabilized,
        "shake_reduction": shake_reduction,
        "mean_tracks": float(np.mean(track_counts)) if track_counts else 0.0,
        "mean_inliers": float(np.mean(inlier_counts)) if inlier_counts else 0.0,
        "final_estimate_width": args.estimate_width,
        "final_estimate_height": args.estimate_height,
        "final_fb_check": args.fb_check,
        "final_interpolation": args.warp_interpolation,
        "decisions": ";".join(decisions[-5:]),
    }


def add_label(frame, text):
    labeled = frame.copy()
    cv2.putText(labeled, text, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    return labeled


def write_comparison_video(frames, results):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        COMPARISON_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (width * 4, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not write {COMPARISON_VIDEO!r}")

    for index, raw in enumerate(frames):
        panels = [
            add_label(raw, "raw"),
            add_label(results["video_stabilization"]["outputs"][index], "video_stabilization"),
            add_label(results["jetson_stabilization"]["outputs"][index], "jetson_stabilization"),
            add_label(results["adaptive_stabilization"]["outputs"][index], "adaptive_stabilization"),
        ]
        writer.write(cv2.hconcat(panels))
    writer.release()


def write_metrics(results):
    with open(METRICS_CSV, "w", newline="") as metrics_file:
        fields = [
            "name",
            "process_fps",
            "mean_raw_motion",
            "mean_stabilized_motion",
            "shake_reduction",
            "mean_tracks",
            "mean_inliers",
            "final_estimate_width",
            "final_estimate_height",
            "final_fb_check",
            "final_interpolation",
            "decisions",
        ]
        writer = csv.DictWriter(metrics_file, fieldnames=fields)
        writer.writeheader()
        for name, result in results.items():
            row = {"name": name}
            row.update({key: value for key, value in result.items() if key != "outputs"})
            writer.writerow(row)


def print_summary(results):
    print()
    print("Pipeline comparison on identical captured frames")
    print(
        f"{'pipeline':<24} {'fps':>8} {'raw px':>9} {'stab px':>9} "
        f"{'reduction':>10} {'tracks':>8} {'inliers':>8}"
    )
    for name, result in results.items():
        print(
            f"{name:<24} {result['process_fps']:8.1f} "
            f"{result['mean_raw_motion']:9.2f} {result['mean_stabilized_motion']:9.2f} "
            f"{result['shake_reduction']:9.1f}% {result['mean_tracks']:8.1f} "
            f"{result['mean_inliers']:8.1f}"
        )


def main():
    print(f"Capturing {RECORD_SECONDS:.1f}s from {SOURCE!r} with {BACKEND}")
    frames = capture_clip()
    print(f"Captured {len(frames)} frames at {frames[0].shape[1]}x{frames[0].shape[0]}")

    jetson_config = load_jetson_config("jetson_config.yaml")
    adaptive_config = load_adaptive_config("adaptive_config.yaml")

    pipelines = {
        "video_stabilization": pipeline_args(640, 360, 1.02, 18.0 / FPS),
        "jetson_stabilization": args_from_config(jetson_config),
        "adaptive_stabilization": args_from_config(adaptive_config),
    }

    results = {}
    for name, args in pipelines.items():
        print(f"Processing {name}...")
        results[name] = process_frames(frames, args, adaptive=(name == "adaptive_stabilization"))

    print_summary(results)
    write_metrics(results)
    print(f"Metrics: {METRICS_CSV}")
    if WRITE_COMPARISON_VIDEO:
        write_comparison_video(frames, results)
        print(f"Comparison video: {COMPARISON_VIDEO}")


if __name__ == "__main__":
    main()

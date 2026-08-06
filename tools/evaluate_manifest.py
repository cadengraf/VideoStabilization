#!/usr/bin/env python3
"""Run JetsonStab reproducibly over a video-disjoint manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from jetson_stabilizer.config import load_config
from jetson_stabilizer.core import (
    VideoStabilizer,
    centered_params,
    matrix_from_centered_params,
)


RESULT_FIELDS = [
    "id",
    "split",
    "category",
    "input",
    "status",
    "error",
    "frames",
    "width",
    "height",
    "fps",
    "processing_fps",
    "acceptance_fraction",
    "phase_fallback_fraction",
    "mean_confidence",
    "raw_hf_pixel_equivalent",
    "output_hf_pixel_equivalent",
    "trajectory_reduction_percent",
    "mean_zoom",
    "max_zoom",
    "zoom_velocity_rms",
    "mean_valid_pixel_ratio",
    "minimum_valid_pixel_ratio",
    "motion_ms_mean",
    "motion_ms_p95",
    "warp_ms_mean",
    "warp_ms_p95",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--config", default="configs/jetson_balanced.yaml")
    parser.add_argument("--output-dir", default="results/manifest-evaluation")
    parser.add_argument("--split", default="")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def high_frequency_rms(poses):
    if len(poses) < 3:
        return np.zeros(3)
    acceleration = np.diff(poses, n=2, axis=0)
    return np.sqrt(np.mean(acceleration * acceleration, axis=0))


def evaluate_video(path: Path, config, max_frames: int):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError("could not open video")
    fps = capture.get(cv2.CAP_PROP_FPS) or config.capture.fps
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    local_config = deepcopy(config)
    local_config.capture.fps = fps
    stabilizer = VideoStabilizer(local_config)
    raw_poses = []
    output_poses = []
    accepted = []
    fallback = []
    confidences = []
    zooms = []
    valid_ratios = []
    motion_times = []
    warp_times = []
    process_seconds = 0.0

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            start = perf_counter()
            result = stabilizer.process(frame, 1.0 / max(fps, 1.0))
            process_seconds += perf_counter() - start
            frame_size = (frame.shape[1], frame.shape[0])
            raw_path = matrix_from_centered_params(result.raw_pose, frame_size)
            output_pose = centered_params(result.correction @ raw_path, frame_size)
            raw_poses.append(result.raw_pose[:3])
            output_poses.append(output_pose[:3])
            if result.motion.method != "initial":
                accepted.append(result.motion.accepted)
                fallback.append(result.motion.method == "phase")
                confidences.append(result.motion.confidence)
            zooms.append(result.zoom)
            valid_ratios.append(result.valid_ratio)
            motion_times.append(result.motion_ms)
            warp_times.append(result.warp_ms)
            if max_frames and len(raw_poses) >= max_frames:
                break
    finally:
        capture.release()

    if not raw_poses:
        raise RuntimeError("video contained no readable frames")
    raw_poses = np.asarray(raw_poses)
    output_poses = np.asarray(output_poses)
    raw_hf = high_frequency_rms(raw_poses)
    output_hf = high_frequency_rms(output_poses)
    diagonal = float(np.hypot(width, height))
    raw_equivalent = float(
        np.hypot(raw_hf[0], raw_hf[1]) + raw_hf[2] * diagonal * 0.5
    )
    output_equivalent = float(
        np.hypot(output_hf[0], output_hf[1]) + output_hf[2] * diagonal * 0.5
    )
    zooms = np.asarray(zooms)
    accepted_array = np.asarray(accepted, dtype=bool)
    confidences = np.asarray(confidences)
    return {
        "frames": len(raw_poses),
        "width": width,
        "height": height,
        "fps": fps,
        "processing_fps": len(raw_poses) / max(process_seconds, 1e-9),
        "acceptance_fraction": float(np.mean(accepted_array))
        if len(accepted_array)
        else 0.0,
        "phase_fallback_fraction": float(np.mean(fallback)) if fallback else 0.0,
        "mean_confidence": float(
            np.mean(confidences[accepted_array]) if np.any(accepted_array) else 0.0
        ),
        "raw_hf_pixel_equivalent": raw_equivalent,
        "output_hf_pixel_equivalent": output_equivalent,
        "trajectory_reduction_percent": float(
            100.0 * (1.0 - output_equivalent / max(raw_equivalent, 1e-9))
        ),
        "mean_zoom": float(np.mean(zooms)),
        "max_zoom": float(np.max(zooms)),
        "zoom_velocity_rms": float(np.sqrt(np.mean(np.diff(zooms) ** 2)))
        if len(zooms) > 1
        else 0.0,
        "mean_valid_pixel_ratio": float(np.mean(valid_ratios)),
        "minimum_valid_pixel_ratio": float(np.min(valid_ratios)),
        "motion_ms_mean": float(np.mean(motion_times)),
        "motion_ms_p95": float(np.percentile(motion_times, 95)),
        "warp_ms_mean": float(np.mean(warp_times)),
        "warp_ms_p95": float(np.percentile(warp_times, 95)),
    }


def bootstrap_summary(rows, samples, seed):
    metrics = [
        "processing_fps",
        "acceptance_fraction",
        "trajectory_reduction_percent",
        "mean_zoom",
        "minimum_valid_pixel_ratio",
        "motion_ms_p95",
        "warp_ms_p95",
    ]
    successful = [row for row in rows if row["status"] == "ok"]
    summary = {
        "videos_total": len(rows),
        "videos_successful": len(successful),
        "completion_fraction": len(successful) / max(len(rows), 1),
        "metric_warning": (
            "Trajectory reduction is derived from the stabilizer's motion "
            "estimator and is not an independent headline quality metric."
        ),
    }
    if not successful:
        return summary
    rng = np.random.default_rng(seed)
    for metric in metrics:
        values = np.asarray([float(row[metric]) for row in successful])
        draws = rng.choice(values, size=(samples, len(values)), replace=True)
        means = np.mean(draws, axis=1)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "bootstrap_mean_ci95": [
                float(np.percentile(means, 2.5)),
                float(np.percentile(means, 97.5)),
            ],
        }
    return summary


def main():
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    config_path = Path(args.config).resolve()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    cv2.setNumThreads(config.runtime.cv_threads)
    with manifest_path.open(newline="", encoding="utf-8") as manifest_file:
        entries = list(csv.DictReader(manifest_file))
    required = {"id", "input", "split", "category"}
    if not entries or not required.issubset(entries[0]):
        raise ValueError(
            "Manifest must have id,input,split,category columns and at least one row"
        )
    if args.split:
        entries = [entry for entry in entries if entry["split"] == args.split]

    results = []
    for index, entry in enumerate(entries, start=1):
        input_path = Path(entry["input"])
        if not input_path.is_absolute():
            input_path = (manifest_path.parent / input_path).resolve()
        print(f"[{index}/{len(entries)}] {entry['id']}: {input_path}")
        base = {
            "id": entry["id"],
            "split": entry["split"],
            "category": entry["category"],
            "input": str(input_path),
            "status": "ok",
            "error": "",
        }
        try:
            base.update(evaluate_video(input_path, config, args.max_frames))
        except Exception as error:
            base["status"] = "failed"
            base["error"] = str(error)
            if args.fail_fast:
                raise
        results.append(base)

    per_video_path = output_dir / "per_video.csv"
    with per_video_path.open("w", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for row in results:
            writer.writerow({field: row.get(field, "") for field in RESULT_FIELDS})

    summary = bootstrap_summary(results, args.bootstrap_samples, args.seed)
    summary["metadata"] = {
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "opencv": cv2.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "split_filter": args.split,
        "max_frames_per_video": args.max_frames,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Per-video results: {per_video_path}")
    print(f"Aggregate summary: {summary_path}")
    if any(row["status"] != "ok" for row in results):
        raise SystemExit("one or more videos failed; see per_video.csv")


if __name__ == "__main__":
    main()

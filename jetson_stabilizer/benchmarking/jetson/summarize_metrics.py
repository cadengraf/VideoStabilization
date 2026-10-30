#!/usr/bin/env python3
"""Summarize JetsonStab per-frame logs without hiding estimator failures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_csv")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument(
        "--input-video",
        help="infer width and height from this prerecorded video",
    )
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def percentile(values, quantile):
    return float(np.percentile(values, quantile)) if len(values) else 0.0


def high_frequency_rms(poses):
    if len(poses) < 3:
        return np.zeros(3)
    acceleration = np.diff(poses, n=2, axis=0)
    return np.sqrt(np.mean(acceleration * acceleration, axis=0))


def summarize(path: Path, width: int, height: int):
    with path.open(newline="", encoding="utf-8") as metrics_file:
        rows = list(csv.DictReader(metrics_file))
    if not rows:
        raise ValueError(f"No metric rows in {path}")

    numeric = lambda key: np.asarray([float(row[key]) for row in rows])
    raw_pose = np.column_stack(
        [numeric("raw_x"), numeric("raw_y"), numeric("raw_angle_rad")]
    )
    output_pose = np.column_stack(
        [numeric("output_x"), numeric("output_y"), numeric("output_angle_rad")]
    )
    raw_hf = high_frequency_rms(raw_pose)
    output_hf = high_frequency_rms(output_pose)
    diagonal = float(np.hypot(width, height))
    raw_equivalent = float(
        np.hypot(raw_hf[0], raw_hf[1]) + raw_hf[2] * diagonal * 0.5
    )
    output_equivalent = float(
        np.hypot(output_hf[0], output_hf[1]) + output_hf[2] * diagonal * 0.5
    )
    attempted = np.asarray([row["motion_method"] != "initial" for row in rows])
    accepted = numeric("motion_accepted")[attempted]
    fallback = np.asarray([row["motion_method"] == "phase" for row in rows])[attempted]
    zoom = numeric("zoom")
    valid = numeric("valid_pixel_ratio")
    latency = numeric("end_to_end_ms")
    read_ms = numeric("read_ms")
    motion_ms = numeric("motion_ms")
    stage = lambda key: numeric(key) if key in rows[0] else np.zeros(len(rows))
    resize_ms = stage("resize_ms")
    filter_ms = stage("filter_ms")
    crop_ms = stage("crop_ms")
    risk_ms = stage("risk_ms")
    feature_detection_ms = (
        numeric("feature_detection_ms")
        if "feature_detection_ms" in rows[0]
        else np.zeros(len(rows))
    )
    feature_tracking_ms = (
        numeric("feature_tracking_ms")
        if "feature_tracking_ms" in rows[0]
        else np.zeros(len(rows))
    )
    model_fit_ms = (
        numeric("model_fit_ms")
        if "model_fit_ms" in rows[0]
        else np.zeros(len(rows))
    )
    tracking_model_ms = (
        numeric("tracking_model_ms")
        if "tracking_model_ms" in rows[0]
        else np.zeros(len(rows))
    )
    learned_extraction_ms = (
        numeric("learned_extraction_ms")
        if "learned_extraction_ms" in rows[0]
        else np.zeros(len(rows))
    )
    learned_matching_ms = (
        numeric("learned_matching_ms")
        if "learned_matching_ms" in rows[0]
        else np.zeros(len(rows))
    )
    if "learned_used" in rows[0]:
        learned_used = numeric("learned_used")
    elif "learned_selected" in rows[0]:
        learned_used = numeric("learned_selected")
    else:
        learned_used = np.zeros(len(rows))
    phase_ms = (
        numeric("phase_ms") if "phase_ms" in rows[0] else np.zeros(len(rows))
    )
    warp_ms = numeric("warp_ms")
    preview_ms = numeric("preview_ms")
    confidence = numeric("confidence")[attempted]
    dropped = numeric("dropped_since_previous")
    fps = numeric("fps")
    rotation_intent = (
        numeric("rotation_intent") if "rotation_intent" in rows[0] else np.zeros(len(rows))
    )
    correction_fraction = (
        numeric("correction_fraction")
        if "correction_fraction" in rows[0]
        else np.ones(len(rows))
    )
    risk_active = (
        numeric("risk_active") if "risk_active" in rows[0] else np.zeros(len(rows))
    )
    risk_score = (
        numeric("risk_score") if "risk_score" in rows[0] else np.zeros(len(rows))
    )
    risk_retention = (
        numeric("risk_retention")
        if "risk_retention" in rows[0]
        else np.ones(len(rows))
    )

    return {
        "frames": len(rows),
        "resolution": [width, height],
        "throughput_fps": float(fps[-1]),
        "acceptance_fraction": float(np.mean(accepted)) if len(accepted) else 0.0,
        "rejection_fraction": float(1.0 - np.mean(accepted))
        if len(accepted)
        else 0.0,
        "phase_fallback_fraction": float(np.mean(fallback)) if len(fallback) else 0.0,
        "mean_confidence_on_accepted": float(
            np.mean(confidence[accepted > 0]) if np.any(accepted > 0) else 0.0
        ),
        "total_capture_drops": int(np.sum(dropped)),
        "rotation_intent": {
            "mean": float(np.mean(rotation_intent)),
            "active_fraction": float(np.mean(rotation_intent >= 0.5)),
        },
        "trajectory_diagnostic": {
            "raw_hf_pixel_equivalent": raw_equivalent,
            "output_hf_pixel_equivalent": output_equivalent,
            "reduction_percent": float(
                100.0 * (1.0 - output_equivalent / max(raw_equivalent, 1e-9))
            ),
            "warning": (
                "Estimator-derived diagnostic; do not report as an independent "
                "paper quality metric."
            ),
        },
        "crop": {
            "mean_zoom": float(np.mean(zoom)),
            "p95_zoom": percentile(zoom, 95),
            "max_zoom": float(np.max(zoom)),
            "zoom_velocity_rms": float(np.sqrt(np.mean(np.diff(zoom) ** 2)))
            if len(zoom) > 1
            else 0.0,
            "mean_valid_pixel_ratio": float(np.mean(valid)),
            "minimum_valid_pixel_ratio": float(np.min(valid)),
            "mean_correction_fraction": float(np.mean(correction_fraction)),
            "p05_correction_fraction": percentile(correction_fraction, 5),
        },
        "risk": {
            "activation_fraction": float(np.mean(risk_active >= 0.5)),
            "score_mean": float(np.mean(risk_score)),
            "score_p95": percentile(risk_score, 95),
            "retention_mean": float(np.mean(risk_retention)),
            "retention_p05": percentile(risk_retention, 5),
        },
        "timing_ms": {
            "latency_p50": percentile(latency, 50),
            "latency_p95": percentile(latency, 95),
            "latency_p99": percentile(latency, 99),
            "read_mean": float(np.mean(read_ms)),
            "read_p95": percentile(read_ms, 95),
            "motion_mean": float(np.mean(motion_ms)),
            "motion_p95": percentile(motion_ms, 95),
            "resize_p95": percentile(resize_ms, 95),
            "filter_p95": percentile(filter_ms, 95),
            "crop_p95": percentile(crop_ms, 95),
            "risk_p95": percentile(risk_ms, 95),
            "feature_detection_mean": float(np.mean(feature_detection_ms)),
            "feature_detection_p95": percentile(feature_detection_ms, 95),
            "feature_tracking_mean": float(np.mean(feature_tracking_ms)),
            "feature_tracking_p95": percentile(feature_tracking_ms, 95),
            "model_fit_mean": float(np.mean(model_fit_ms)),
            "model_fit_p95": percentile(model_fit_ms, 95),
            "tracking_model_mean": float(np.mean(tracking_model_ms)),
            "tracking_model_p95": percentile(tracking_model_ms, 95),
            "learned_extraction_mean": float(np.mean(learned_extraction_ms)),
            "learned_extraction_p95": percentile(learned_extraction_ms, 95),
            "learned_matching_mean": float(np.mean(learned_matching_ms)),
            "learned_matching_p95": percentile(learned_matching_ms, 95),
            "learned_activation_fraction": float(
                np.mean((learned_extraction_ms + learned_matching_ms) > 0.0)
            ),
            "learned_use_fraction": float(np.mean(learned_used >= 0.5)),
            "phase_mean": float(np.mean(phase_ms)),
            "phase_p95": percentile(phase_ms, 95),
            "warp_mean": float(np.mean(warp_ms)),
            "warp_p95": percentile(warp_ms, 95),
            "preview_mean": float(np.mean(preview_ms)),
            "preview_p95": percentile(preview_ms, 95),
            "compute_mean": float(np.mean(motion_ms + warp_ms + preview_ms)),
            "compute_p95": percentile(motion_ms + warp_ms + preview_ms, 95),
        },
    }


def main():
    args = parse_args()
    width, height = args.width, args.height
    if args.input_video:
        import cv2

        capture = cv2.VideoCapture(args.input_video)
        if not capture.isOpened():
            raise SystemExit(f"Could not open input video: {args.input_video}")
        width = round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
    if not width or not height:
        raise SystemExit("Provide --input-video or both --width and --height")
    result = summarize(Path(args.metrics_csv), width, height)
    output = json.dumps(result, indent=2)
    print(output)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

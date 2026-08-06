#!/usr/bin/env python3
"""Deterministic, ground-truth regression benchmark for JetsonStab."""

from __future__ import annotations

import argparse
import json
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/jetson_balanced.yaml")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--moving-foreground", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if deterministic regression thresholds are not met",
    )
    return parser.parse_args()


def make_texture(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    for _ in range(70):
        center = (
            int(rng.integers(0, width)),
            int(rng.integers(0, height)),
        )
        radius = int(rng.integers(3, 18))
        color = tuple(int(value) for value in rng.integers(20, 236, 3))
        cv2.circle(frame, center, radius, color, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "JETSONSTAB",
        (width // 5, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (245, 245, 245),
        3,
        cv2.LINE_AA,
    )
    return frame


def intended_pose(index: int) -> np.ndarray:
    return np.array(
        [
            0.32 * index + 4.0 * np.sin(index / 43.0),
            0.08 * index + 2.0 * np.sin(index / 51.0),
            np.radians(0.012 * index + 0.15 * np.sin(index / 37.0)),
            0.0,
        ]
    )


def camera_pose(index: int, rng: np.random.Generator) -> np.ndarray:
    intended = intended_pose(index)
    if index == 0:
        return intended
    shake = np.array(
        [
            rng.normal(0.0, 3.2),
            rng.normal(0.0, 2.2),
            rng.normal(0.0, np.radians(0.36)),
            0.0,
        ]
    )
    return intended + shake


def add_foreground(frame: np.ndarray, index: int) -> None:
    height, width = frame.shape[:2]
    box_width = max(50, width // 6)
    box_height = max(70, height // 3)
    x = int((index * 5) % (width + box_width) - box_width)
    y = height // 2 - box_height // 2
    cv2.rectangle(
        frame,
        (x, y),
        (x + box_width, y + box_height),
        (20, 40, 230),
        -1,
    )
    cv2.circle(
        frame,
        (x + box_width // 2, y + box_height // 3),
        box_width // 5,
        (230, 210, 180),
        -1,
    )


def high_frequency_rms(poses: np.ndarray) -> np.ndarray:
    acceleration = np.diff(poses, n=2, axis=0)
    return np.sqrt(np.mean(acceleration * acceleration, axis=0))


def run_benchmark(config, frame_count, width, height, seed, moving_foreground):
    config = deepcopy(config)
    cv2.setNumThreads(config.runtime.cv_threads)
    config.capture.width = width
    config.capture.height = height
    config.capture.fps = 30.0
    rng = np.random.default_rng(seed)
    texture = make_texture(width, height, rng)
    stabilizer = VideoStabilizer(config)
    frame_size = (width, height)
    raw_poses = []
    intended_poses = []
    stabilized_poses = []
    transform_errors = []
    accepted = 0
    fallback = 0
    valid_ratios = []
    previous_path = np.eye(3)
    start = perf_counter()

    for index in range(frame_count):
        pose = camera_pose(index, rng)
        intended_poses.append(intended_pose(index))
        path = matrix_from_centered_params(pose, frame_size)
        frame = cv2.warpAffine(
            texture,
            path[:2].astype(np.float32),
            frame_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if moving_foreground:
            add_foreground(frame, index)
        result = stabilizer.process(frame, 1.0 / config.capture.fps)
        effective_path = result.correction @ path
        raw_poses.append(pose)
        stabilized_poses.append(centered_params(effective_path, frame_size))
        valid_ratios.append(result.valid_ratio)

        if index > 0:
            true_step = path @ np.linalg.inv(previous_path)
            error = result.motion.matrix @ np.linalg.inv(true_step)
            transform_errors.append(centered_params(error, frame_size))
            accepted += int(result.motion.accepted)
            fallback += int(result.motion.method == "phase")
        previous_path = path

    elapsed = perf_counter() - start
    raw_poses = np.asarray(raw_poses)
    intended_poses = np.asarray(intended_poses)
    stabilized_poses = np.asarray(stabilized_poses)
    errors = np.asarray(transform_errors)
    warmup = min(15, max(0, frame_count // 10))
    raw_hf = high_frequency_rms(raw_poses[warmup:])
    stabilized_hf = high_frequency_rms(stabilized_poses[warmup:])
    diagonal = float(np.hypot(width, height))
    raw_pixel_equivalent = float(
        np.hypot(raw_hf[0], raw_hf[1]) + raw_hf[2] * diagonal * 0.5
    )
    stabilized_pixel_equivalent = float(
        np.hypot(stabilized_hf[0], stabilized_hf[1])
        + stabilized_hf[2] * diagonal * 0.5
    )
    tail = slice(max(warmup, frame_count // 2), frame_count)
    frame_axis = np.arange(frame_count, dtype=np.float64)[tail]
    intended_velocity = np.polyfit(frame_axis, intended_poses[tail, 0], 1)[0]
    output_velocity = np.polyfit(frame_axis, stabilized_poses[tail, 0], 1)[0]
    endpoint_pan_lag = float(
        np.linalg.norm(stabilized_poses[-1, :2] - intended_poses[-1, :2])
    )
    return {
        "frames": frame_count,
        "resolution": [width, height],
        "moving_foreground": moving_foreground,
        "processing_fps": frame_count / max(elapsed, 1e-9),
        "accepted_fraction": accepted / max(frame_count - 1, 1),
        "phase_fallback_fraction": fallback / max(frame_count - 1, 1),
        "mean_valid_pixel_ratio": float(np.mean(valid_ratios)),
        "minimum_valid_pixel_ratio": float(np.min(valid_ratios)),
        "motion_translation_mae_px": float(np.mean(np.linalg.norm(errors[:, :2], axis=1))),
        "motion_rotation_mae_deg": float(np.degrees(np.mean(np.abs(errors[:, 2])))),
        "raw_hf_pixel_equivalent": raw_pixel_equivalent,
        "stabilized_hf_pixel_equivalent": stabilized_pixel_equivalent,
        "shake_reduction_percent": float(
            100.0
            * (1.0 - stabilized_pixel_equivalent / max(raw_pixel_equivalent, 1e-9))
        ),
        "deliberate_pan_velocity_gain": float(
            output_velocity / max(abs(intended_velocity), 1e-9)
        ),
        "endpoint_pan_lag_px": endpoint_pan_lag,
        "raw_translation_acceleration_rms_px": float(np.hypot(raw_hf[0], raw_hf[1])),
        "stabilized_translation_acceleration_rms_px": float(
            np.hypot(stabilized_hf[0], stabilized_hf[1])
        ),
        "raw_rotation_acceleration_rms_deg": float(np.degrees(raw_hf[2])),
        "stabilized_rotation_acceleration_rms_deg": float(
            np.degrees(stabilized_hf[2])
        ),
    }


def main():
    args = parse_args()
    config = load_config(args.config)
    result = run_benchmark(
        config,
        args.frames,
        args.width,
        args.height,
        args.seed,
        args.moving_foreground,
    )
    output = json.dumps(result, indent=2)
    print(output)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")
    if args.check:
        failures = []
        checks = [
            (result["accepted_fraction"] >= 0.90, "accepted_fraction < 0.90"),
            (
                result["motion_translation_mae_px"] <= 1.0,
                "motion_translation_mae_px > 1.0",
            ),
            (
                result["motion_rotation_mae_deg"] <= 0.20,
                "motion_rotation_mae_deg > 0.20",
            ),
            (
                result["shake_reduction_percent"] >= 70.0,
                "shake_reduction_percent < 70",
            ),
            (
                result["minimum_valid_pixel_ratio"] >= 0.999,
                "minimum_valid_pixel_ratio < 0.999",
            ),
            (
                0.75 <= result["deliberate_pan_velocity_gain"] <= 1.25,
                "deliberate_pan_velocity_gain outside [0.75, 1.25]",
            ),
        ]
        failures.extend(message for passed, message in checks if not passed)
        if failures:
            raise SystemExit("synthetic regression failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()

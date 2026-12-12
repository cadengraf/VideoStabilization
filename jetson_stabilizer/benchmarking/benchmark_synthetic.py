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

from jetson_stabilizer.config import apply_overrides, load_config
from jetson_stabilizer.causal_global_stabilization.transform_geometry import (
    centered_params,
    matrix_from_centered_params,
)
from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hardware/jetson_balanced.yaml")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--output-json", default="")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="typed research override; repeatable for controlled ablations",
    )
    parser.add_argument("--moving-foreground", action="store_true")
    parser.add_argument("--foreground-guard", action=argparse.BooleanOptionalAction,
                        default=False, help="Explicit guard mode; default preserves historical engine tests")
    parser.add_argument(
        "--stress-profile",
        choices=("none", "blur", "parallax", "rolling-shutter", "feature-loss", "crop-saturation", "combined"),
        default="none",
        help="deterministic image-formation stress applied after camera motion",
    )
    parser.add_argument(
        "--motion-profile",
        choices=("handheld", "quick-rotation"),
        default="handheld",
        help="deterministic camera-intent trajectory",
    )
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


def intended_pose(index: int, motion_profile: str = "handheld") -> np.ndarray:
    if motion_profile == "quick-rotation":
        # Two deliberate 15 degree/s turns with stationary intervals. Abrupt
        # starts and stops expose angular lag and crop-projection chatter.
        if index < 30:
            angle_degrees = 0.0
        elif index < 90:
            angle_degrees = 0.5 * (index - 30)
        elif index < 120:
            angle_degrees = 30.0
        elif index < 180:
            angle_degrees = 30.0 - 0.5 * (index - 120)
        else:
            angle_degrees = 0.0
        return np.array([0.0, 0.0, np.radians(angle_degrees), 0.0])
    return np.array(
        [
            0.32 * index + 4.0 * np.sin(index / 43.0),
            0.08 * index + 2.0 * np.sin(index / 51.0),
            np.radians(0.012 * index + 0.15 * np.sin(index / 37.0)),
            0.0,
        ]
    )


def camera_pose(
    index: int,
    rng: np.random.Generator,
    motion_profile: str = "handheld",
) -> np.ndarray:
    intended = intended_pose(index, motion_profile)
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


def apply_stress(
    frame: np.ndarray,
    texture: np.ndarray,
    path: np.ndarray,
    index: int,
    stress_profile: str,
) -> np.ndarray:
    """Apply deterministic non-global effects without changing camera truth."""
    if stress_profile == "none":
        return frame
    result = frame.copy()
    profiles = (
        ("blur", "parallax", "rolling-shutter", "feature-loss")
        if stress_profile == "combined"
        else (stress_profile,)
    )
    height, width = result.shape[:2]

    if "parallax" in profiles:
        local = path.copy()
        local[0, 2] += 9.0 * np.sin(index / 5.0)
        local[1, 2] += 4.0 * np.cos(index / 8.0)
        layer = cv2.warpAffine(
            texture,
            local[:2].astype(np.float32),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(
            mask,
            (width // 2, height // 2),
            (width // 4, height // 3),
            0,
            0,
            360,
            255,
            -1,
        )
        mask = cv2.GaussianBlur(mask, (21, 21), 0).astype(np.float32) / 255.0
        result = (
            result.astype(np.float32) * (1.0 - mask[..., None])
            + layer.astype(np.float32) * mask[..., None]
        ).astype(np.uint8)

    if "rolling-shutter" in profiles:
        y, x = np.indices((height, width), dtype=np.float32)
        row = y / max(height - 1, 1) - 0.5
        amplitude = 7.0 * np.sin(index / 4.5)
        map_x = x + amplitude * row
        map_y = y + 1.5 * np.cos(index / 6.0) * row
        result = cv2.remap(
            result,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    if "feature-loss" in profiles:
        left = int(width * (0.05 + 0.12 * (1.0 + np.sin(index / 13.0))))
        right = min(width, left + int(width * 0.48))
        region = result[:, left:right]
        if region.size:
            region = cv2.GaussianBlur(region, (31, 31), 9.0)
            flat = np.full_like(region, int(80 + 20 * np.sin(index / 17.0)))
            result[:, left:right] = cv2.addWeighted(region, 0.25, flat, 0.75, 0.0)

    if "blur" in profiles:
        length = 7 + 2 * (index % 4)
        kernel = np.zeros((length, length), dtype=np.float32)
        kernel[length // 2, :] = 1.0 / length
        result = cv2.filter2D(result, -1, kernel)
    return result


def high_frequency_rms(poses: np.ndarray) -> np.ndarray:
    acceleration = np.diff(poses, n=2, axis=0)
    return np.sqrt(np.mean(acceleration * acceleration, axis=0))


def run_benchmark(
    config,
    frame_count,
    width,
    height,
    seed,
    moving_foreground,
    motion_profile="handheld",
    stress_profile="none",
    foreground_guard=False,
):
    config = deepcopy(config)
    cv2.setNumThreads(config.runtime.cv_threads)
    config.capture.width = width
    config.capture.height = height
    config.capture.fps = 30.0
    rng = np.random.default_rng(seed)
    texture = make_texture(width, height, rng)
    stabilizer = StabilizationPipeline(config, foreground_guard=foreground_guard)
    frame_size = (width, height)
    raw_poses = []
    intended_poses = []
    stabilized_poses = []
    transform_errors = []
    accepted = 0
    fallback = 0
    valid_ratios = []
    rotation_intents = []
    correction_fractions = []
    risk_active = []
    risk_scores = []
    risk_retentions = []
    previous_path = np.eye(3)
    start = perf_counter()

    for index in range(frame_count):
        pose = camera_pose(index, rng, motion_profile)
        if stress_profile == "crop-saturation":
            pose = pose + np.array(
                [
                    17.0 * np.sin(index * 1.31),
                    11.0 * np.sin(index * 1.73),
                    np.radians(0.9 * np.sin(index * 1.17)),
                    0.0,
                ]
            )
        intended_poses.append(intended_pose(index, motion_profile))
        path = matrix_from_centered_params(pose, frame_size)
        frame = cv2.warpAffine(
            texture,
            path[:2].astype(np.float32),
            frame_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frame = apply_stress(frame, texture, path, index, stress_profile)
        if moving_foreground:
            add_foreground(frame, index)
        result = stabilizer.process(frame, 1.0 / config.capture.fps)
        effective_path = result.correction @ path
        effective_pose = centered_params(effective_path, frame_size)
        raw_poses.append(pose)
        stabilized_poses.append(effective_pose)
        valid_ratios.append(result.valid_ratio)
        rotation_intents.append(result.rotation_intent)
        correction_fractions.append(result.correction_fraction)
        risk_active.append(result.risk_active)
        risk_scores.append(result.risk_score)
        risk_retentions.append(result.risk_retention)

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
    intended_rotation_steps = np.diff(intended_poses[:, 2])
    output_rotation_steps = np.diff(stabilized_poses[:, 2])
    active_rotation = np.abs(intended_rotation_steps) >= np.radians(0.1)
    rotation_denominator = float(
        np.dot(intended_rotation_steps[active_rotation], intended_rotation_steps[active_rotation])
    )
    deliberate_rotation_gain = (
        float(
            np.dot(
                output_rotation_steps[active_rotation],
                intended_rotation_steps[active_rotation],
            )
            / rotation_denominator
        )
        if rotation_denominator > 1e-12
        else 1.0
    )
    rotation_lag_degrees = np.degrees(
        np.abs(stabilized_poses[:, 2] - intended_poses[:, 2])
    )
    deliberate_pan_velocity_gain = (
        float(output_velocity / intended_velocity)
        if abs(intended_velocity) > 1e-6
        else 1.0
    )
    return {
        "frames": frame_count,
        "resolution": [width, height],
        "moving_foreground": moving_foreground,
        "foreground_guard": foreground_guard,
        "motion_profile": motion_profile,
        "stress_profile": stress_profile,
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
        "deliberate_pan_velocity_gain": deliberate_pan_velocity_gain,
        "endpoint_pan_lag_px": endpoint_pan_lag,
        "deliberate_rotation_gain": deliberate_rotation_gain,
        "rotation_lag_p95_deg": float(np.percentile(rotation_lag_degrees, 95)),
        "rotation_lag_max_deg": float(np.max(rotation_lag_degrees)),
        "rotation_intent_active_fraction": float(
            np.mean(np.asarray(rotation_intents) >= 0.5)
        ),
        "crop_projection_active_fraction": float(
            np.mean(np.asarray(correction_fractions) < 0.999)
        ),
        "risk_activation_fraction": float(np.mean(risk_active)),
        "risk_score_p95": float(np.percentile(risk_scores, 95)),
        "risk_retention_p05": float(np.percentile(risk_retentions, 5)),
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
    config = apply_overrides(load_config(args.config), args.set)
    result = run_benchmark(
        config,
        args.frames,
        args.width,
        args.height,
        args.seed,
        args.moving_foreground,
        args.motion_profile,
        args.stress_profile,
        args.foreground_guard,
    )
    output = json.dumps(result, indent=2)
    print(output)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")
    if args.check:
        failures = []
        minimum_acceptance = 0.65 if args.stress_profile != "none" else 0.90
        checks = [
            (
                result["accepted_fraction"] >= minimum_acceptance,
                f"accepted_fraction < {minimum_acceptance:.2f}",
            ),
            (
                result["motion_translation_mae_px"] <= (
                    4.0 if args.stress_profile != "none" else 1.0
                ),
                "motion_translation_mae_px exceeds profile limit",
            ),
            (
                result["motion_rotation_mae_deg"] <= (
                    0.8 if args.stress_profile != "none" else 0.20
                ),
                "motion_rotation_mae_deg exceeds profile limit",
            ),
            (
                result["minimum_valid_pixel_ratio"] >= 0.999,
                "minimum_valid_pixel_ratio < 0.999",
            ),
        ]
        if args.motion_profile == "quick-rotation":
            checks.extend(
                [
                    (
                        result["shake_reduction_percent"] >= 50.0,
                        "shake_reduction_percent < 50",
                    ),
                    (
                        0.70 <= result["deliberate_rotation_gain"] <= 1.30,
                        "deliberate_rotation_gain outside [0.70, 1.30]",
                    ),
                    (
                        result["rotation_lag_p95_deg"] <= 5.0,
                        "rotation_lag_p95_deg > 5.0",
                    ),
                ]
            )
        else:
            checks.extend(
                [
                    (
                        result["shake_reduction_percent"] >= 70.0,
                        "shake_reduction_percent < 70",
                    ),
                    (
                        0.75 <= result["deliberate_pan_velocity_gain"] <= 1.25,
                        "deliberate_pan_velocity_gain outside [0.75, 1.25]",
                    ),
                ]
            )
        failures.extend(message for passed, message in checks if not passed)
        if failures:
            raise SystemExit("synthetic regression failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()

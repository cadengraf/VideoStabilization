"""Capture per-frame QuickRotation decisions with the current stabilizer settings.

Run `python diagnose_quick_rotation.py`. No video is encoded; CSV and JSON are
written to results/diagnostics/quick_rotation/ for inspection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline
from jetson_stabilizer.causal_global_stabilization.transform_geometry import centered_params
from jetson_stabilizer.config import config_dict, load_config
from jetson_stabilizer.datasets import find_motionstab, inspect_motionstab
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


FIELDS = (
    "frame", "time_s", "process_ms", "motion_accepted", "motion_method",
    "confidence", "inliers", "inlier_ratio", "spatial_coverage",
    "reprojection_error", "step_rotation_dps", "raw_angle_deg",
    "smooth_angle_deg", "filter_lag_deg", "output_angle_deg",
    "correction_angle_deg", "raw_angle_accel_deg_per_frame2",
    "output_angle_accel_deg_per_frame2", "acceleration_valid", "crop_fraction", "crop_pressure",
    "uniform_fraction", "rotation_fraction", "translation_fraction",
    "risk_active", "risk_score", "risk_retention", "rotation_intent",
    "gate_retention", "state_reset",
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--clip", type=int, action="append", help="repeat to select clips; default: 27, 2, 4")
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "results" / "diagnostics" / "quick_rotation",
    )
    return parser.parse_args()


def percentile(rows: list[dict], field: str, amount: int = 95) -> float:
    return float(np.percentile([row[field] for row in rows], amount)) if rows else 0.0


def summarize(rows: list[dict], source: Path, config_path: Path) -> dict:
    measured = rows[1:]
    if not measured:
        raise RuntimeError(f"Need at least two readable frames: {source}")
    acceleration_rows = [row for row in measured if row["acceleration_valid"]]
    excess = sorted(
        (
            row for row in acceleration_rows
            if abs(row["output_angle_accel_deg_per_frame2"])
            > abs(row["raw_angle_accel_deg_per_frame2"])
        ),
        key=lambda row: abs(row["output_angle_accel_deg_per_frame2"])
        - abs(row["raw_angle_accel_deg_per_frame2"]),
        reverse=True,
    )[:10]
    return {
        "source": str(source),
        "config": str(config_path),
        "frames": len(rows),
        "estimate_acceptance_fraction": sum(row["motion_accepted"] for row in measured) / len(measured),
        "rejection_methods": {
            method: sum(row["motion_method"] == method for row in measured)
            for method in sorted({row["motion_method"] for row in measured if not row["motion_accepted"]})
        },
        "crop_limited_fraction": sum(row["crop_fraction"] < 0.999 for row in measured) / len(measured),
        "crop_fraction_p05": percentile(measured, "crop_fraction", 5),
        "uniform_fraction_p05": percentile(measured, "uniform_fraction", 5),
        "rotation_fraction_p05": percentile(measured, "rotation_fraction", 5),
        "translation_fraction_p05": percentile(measured, "translation_fraction", 5),
        "risk_active_fraction": sum(row["risk_active"] for row in measured) / len(measured),
        "filter_lag_abs_p95_deg": float(np.percentile([abs(row["filter_lag_deg"]) for row in measured], 95)),
        "step_rotation_abs_p95_dps": float(np.percentile(
            [abs(row["step_rotation_dps"]) for row in measured if row["motion_accepted"]], 95
        )) if any(row["motion_accepted"] for row in measured) else 0.0,
        "raw_angle_accel_abs_p95_deg_per_frame2": float(np.percentile(
            [abs(row["raw_angle_accel_deg_per_frame2"]) for row in acceleration_rows], 95
        )) if acceleration_rows else 0.0,
        "output_angle_accel_abs_p95_deg_per_frame2": float(np.percentile(
            [abs(row["output_angle_accel_deg_per_frame2"]) for row in acceleration_rows], 95
        )) if acceleration_rows else 0.0,
        "largest_extra_output_acceleration_events": [
            {
                "frame": row["frame"],
                "motion_accepted": row["motion_accepted"],
                "motion_method": row["motion_method"],
                "filter_lag_deg": row["filter_lag_deg"],
                "crop_fraction": row["crop_fraction"],
                "risk_retention": row["risk_retention"],
                "raw_accel_deg_per_frame2": row["raw_angle_accel_deg_per_frame2"],
                "output_accel_deg_per_frame2": row["output_angle_accel_deg_per_frame2"],
            }
            for row in excess
        ],
    }


def inspect_clip(source: Path, config_path: Path, output_dir: Path) -> dict:
    config = load_config(config_path)
    config_hash = hashlib.sha256(
        json.dumps(config_dict(config), sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    cv2.setNumThreads(config.runtime.cv_threads)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or config.capture.fps
    config.capture.fps = fps
    stabilizer = StabilizationPipeline(config, foreground_guard=True)
    rows: list[dict] = []
    dt = 1.0 / max(fps, 1.0)
    previous_raw = None
    previous_output = None
    previous_raw_velocity = None
    previous_output_velocity = None
    last_reset_frame = -100
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            start = perf_counter()
            result = stabilizer.process(frame, dt)
            process_ms = (perf_counter() - start) * 1000.0
            size = (frame.shape[1], frame.shape[0])
            motion = result.motion
            correction_angle = float(np.degrees(centered_params(result.correction, size)[2]))
            raw_angle = float(np.degrees(result.raw_pose[2]))
            smooth_angle = float(np.degrees(result.smooth_pose[2]))
            output_angle = raw_angle + correction_angle
            raw_velocity = raw_angle - previous_raw if previous_raw is not None else 0.0
            output_velocity = output_angle - previous_output if previous_output is not None else 0.0
            raw_accel = raw_velocity - previous_raw_velocity if previous_raw_velocity is not None else 0.0
            output_accel = output_velocity - previous_output_velocity if previous_output_velocity is not None else 0.0
            if result.reset:
                last_reset_frame = len(rows)
            acceleration_valid = len(rows) >= 2 and len(rows) - last_reset_frame > 2
            rows.append({
                "frame": len(rows),
                "time_s": len(rows) * dt,
                "process_ms": process_ms,
                "motion_accepted": int(motion.accepted),
                "motion_method": motion.method,
                "confidence": motion.confidence,
                "inliers": motion.inliers,
                "inlier_ratio": motion.inlier_ratio,
                "spatial_coverage": motion.coverage,
                "reprojection_error": motion.reprojection_error,
                "step_rotation_dps": float(np.degrees(centered_params(motion.matrix, size)[2]) / dt) if motion.accepted else 0.0,
                "raw_angle_deg": raw_angle,
                "smooth_angle_deg": smooth_angle,
                "filter_lag_deg": smooth_angle - raw_angle,
                "output_angle_deg": output_angle,
                "correction_angle_deg": correction_angle,
                "raw_angle_accel_deg_per_frame2": raw_accel if acceleration_valid else 0.0,
                "output_angle_accel_deg_per_frame2": output_accel if acceleration_valid else 0.0,
                "acceleration_valid": int(acceleration_valid),
                "crop_fraction": result.correction_fraction,
                "crop_pressure": 1.0 - result.correction_fraction,
                "uniform_fraction": result.uniform_fraction,
                "rotation_fraction": result.rotation_fraction,
                "translation_fraction": result.translation_fraction,
                "risk_active": int(result.risk_active),
                "risk_score": result.risk_score,
                "risk_retention": result.risk_retention,
                "rotation_intent": result.rotation_intent,
                "gate_retention": result.gate_retention,
                "state_reset": int(result.reset),
            })
            previous_raw, previous_output = raw_angle, output_angle
            previous_raw_velocity, previous_output_velocity = raw_velocity, output_velocity
    finally:
        capture.release()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{source.stem}-{config_hash}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, source, config_path)
    summary["effective_config_hash"] = config_hash
    json_path = csv_path.with_suffix(".json")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{source.stem}: {summary['estimate_acceptance_fraction']:.1%} accepted, "
          f"{summary['crop_limited_fraction']:.1%} crop-limited, "
          f"{summary['risk_active_fraction']:.1%} risk-active; {csv_path}", flush=True)
    return summary


def main() -> int:
    use_project_environment()
    args = arguments()
    dataset = (
        inspect_motionstab(args.dataset_root.expanduser().resolve())
        if args.dataset_root else find_motionstab()
    )
    if dataset is None:
        raise SystemExit("MotionStab dataset not found; provide --dataset-root")
    clips = args.clip if args.clip is not None else [27, 2, 4]
    for clip in clips:
        source = dataset.root / "QuickRotation" / f"{clip}-unstab.mp4"
        if not source.is_file():
            raise SystemExit(f"QuickRotation clip not found: {source}")
        inspect_clip(source, args.config.expanduser().resolve(), args.output_dir.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

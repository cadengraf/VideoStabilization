#!/usr/bin/env python3
"""Render a video manifest with a named stabilization method, resumably."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from jetson_stabilizer.config import apply_overrides, config_dict, load_config
from jetson_stabilizer.causal_global_stabilization.transform_geometry import matrix_from_centered_params
from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline


FIELDS = [
    "id", "input", "output", "reference", "split", "category", "method",
    "status", "error", "frames", "processing_fps", "minimum_valid_pixel_ratio",
    "risk_activation_fraction", "risk_retention_p05", "risk_score_p95",
    "gate_activation_fraction", "gate_retention_p05", "turn_speed_p95_dps",
    "crop_pressure_p95", "estimate_acceptance_fraction", "crop_fraction_p05",
    "uniform_fraction_p05", "rotation_fraction_p05", "translation_fraction_p05",
    "learned_activation_fraction", "learned_use_fraction",
]


def write_manifest(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument(
        "--method",
        choices=["identity", "reference", "reencode", "fixed-zoom", "jetsonstab"],
        required=True,
    )
    parser.add_argument("--config", default="configs/hardware/jetson_nano.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="")
    parser.add_argument("--category", default="")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="typed research override; repeatable and recorded in metadata",
    )
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="process only the first N rows")
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--foreground-guard", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def resolve(value: str, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def render_jetsonstab(input_path, output_path, config, max_frames, codec, foreground_guard=False):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("could not open input")
    fps = capture.get(cv2.CAP_PROP_FPS) or config.capture.fps
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("input reported invalid dimensions")
    local_config = deepcopy(config)
    local_config.capture.fps = fps
    stabilizer = StabilizationPipeline(
        local_config, foreground_guard=foreground_guard
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"could not create output with codec {codec!r}")
    frames = 0
    valid_ratios = []
    risk_active = 0
    risk_retentions = []
    risk_scores = []
    gate_retentions = []
    turn_speeds = []
    crop_pressures = []
    crop_fractions = []
    uniform_fractions = []
    rotation_fractions = []
    translation_fractions = []
    estimates_accepted = 0
    learned_activated = 0
    learned_used = 0
    def record(result):
        nonlocal risk_active, estimates_accepted, learned_activated, learned_used
        writer.write(result.frame)
        valid_ratios.append(result.valid_ratio)
        risk_active += int(result.risk_active)
        risk_retentions.append(result.risk_retention)
        risk_scores.append(result.risk_score)
        gate_retentions.append(result.gate_retention)
        turn_speeds.append(result.turn_speed_dps)
        crop_pressures.append(result.crop_pressure)
        crop_fractions.append(result.correction_fraction)
        uniform_fractions.append(result.uniform_fraction)
        rotation_fractions.append(result.rotation_fraction)
        translation_fractions.append(result.translation_fraction)
        estimates_accepted += int(result.motion.accepted)
        learned_activated += int(
            result.motion.learned_extraction_ms
            + result.motion.learned_matching_ms
            > 0.0
        )
        learned_used += int(result.motion.learned_used)

    started = perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            result = stabilizer.process(frame, 1.0 / max(fps, 1.0))
            if result is not None:
                record(result)
            frames += 1
            if max_frames and frames >= max_frames:
                break
        for result in stabilizer.flush():
            record(result)
    finally:
        writer.release()
        capture.release()
    if not frames:
        raise RuntimeError("input contained no readable frames")
    return (
        frames,
        frames / max(perf_counter() - started, 1e-9),
        float(np.min(valid_ratios)),
        risk_active / max(frames, 1),
        float(np.percentile(risk_retentions, 5)),
        float(np.percentile(risk_scores, 95)),
        sum(value < 0.999 for value in gate_retentions) / frames,
        float(np.percentile(gate_retentions, 5)),
        float(np.percentile(turn_speeds, 95)),
        float(np.percentile(crop_pressures, 95)),
        estimates_accepted / frames,
        float(np.percentile(crop_fractions, 5)),
        float(np.percentile(uniform_fractions, 5)),
        float(np.percentile(rotation_fractions, 5)),
        float(np.percentile(translation_fractions, 5)),
        learned_activated / max(frames, 1),
        learned_used / max(frames, 1),
    )


def render_control(input_path, output_path, max_frames, codec, zoom=1.0):
    """Render codec and static-zoom controls through the identical warp path."""
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("could not open input")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"could not create output with codec {codec!r}")
    warp = matrix_from_centered_params(
        np.array([0.0, 0.0, 0.0, np.log(zoom)], dtype=np.float64),
        (width, height),
    )
    frames = 0
    started = perf_counter()
    try:
        while not max_frames or frames < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if zoom != 1.0:
                frame = cv2.warpAffine(
                    frame,
                    warp[:2].astype(np.float32),
                    (width, height),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            writer.write(frame)
            frames += 1
    finally:
        capture.release()
        writer.release()
    if not frames:
        raise RuntimeError("input contained no readable frames")
    return frames, frames / max(perf_counter() - started, 1e-9)


def main():
    args = parse_args()
    manifest = Path(args.manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    required = {"id", "input", "split", "category"}
    if not entries or not required.issubset(entries[0]):
        raise ValueError(f"manifest must contain {sorted(required)}")
    if args.split:
        entries = [row for row in entries if row["split"] == args.split]
    if args.category:
        entries = [row for row in entries if row["category"] == args.category]
    if args.limit:
        entries = entries[: args.limit]
    config = (
        apply_overrides(load_config(args.config), args.set)
        if args.method in {"jetsonstab", "fixed-zoom"}
        else None
    )
    cv2.setNumThreads(config.runtime.cv_threads if config else 1)
    rendered_manifest = output_dir / "manifest.csv"
    previous_rows = {}
    if rendered_manifest.is_file() and not args.overwrite:
        with rendered_manifest.open(newline="", encoding="utf-8") as handle:
            previous_rows = {row["id"]: row for row in csv.DictReader(handle)}
    rows = []
    for index, entry in enumerate(entries, start=1):
        input_path = resolve(entry["input"], manifest.parent)
        output_path = input_path
        row = {
            "id": entry["id"], "input": str(input_path),
            "reference": str(resolve(entry["reference"], manifest.parent))
            if entry.get("reference") else "",
            "split": entry["split"], "category": entry["category"],
            "method": args.method, "status": "ok", "error": "",
        }
        print(f"[{index}/{len(entries)}] {entry['id']}", flush=True)
        try:
            if args.method in {"identity", "reference"}:
                if args.method == "reference":
                    if not entry.get("reference"):
                        raise RuntimeError("manifest row has no reference video")
                    output_path = resolve(entry["reference"], manifest.parent)
                capture = cv2.VideoCapture(str(output_path))
                frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                capture.release()
                if frames <= 0:
                    raise RuntimeError("identity/reference output is unreadable")
                row.update(frames=frames, processing_fps="")
            else:
                relative = Path(*Path(entry["id"]).parts).with_suffix(".mp4")
                output_path = output_dir / "videos" / relative
                previous = previous_rows.get(entry["id"])
                cached = (
                    output_path.is_file()
                    and not args.overwrite
                    and previous is not None
                    and previous.get("output") == str(output_path)
                    and previous.get("status") == "ok"
                )
                if cached:
                    capture = cv2.VideoCapture(str(output_path))
                    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    capture.release()
                    if frames <= 0:
                        raise RuntimeError("existing output is unreadable; use --overwrite")
                    row.update(frames=frames, processing_fps="")
                    row.update({
                        field: previous.get(field, "")
                        for field in FIELDS
                        if field not in row or field in {"frames", "processing_fps"}
                    })
                else:
                    temporary_output = output_path.with_name(output_path.stem + ".part.mp4")
                    if args.method == "jetsonstab":
                        (
                            frames,
                            processing_fps,
                            minimum_valid,
                            risk_activation,
                            risk_retention_p05,
                            risk_score_p95,
                            gate_activation_fraction,
                            gate_retention_p05,
                            turn_speed_p95_dps,
                            crop_pressure_p95,
                            estimate_acceptance_fraction,
                            crop_fraction_p05,
                            uniform_fraction_p05,
                            rotation_fraction_p05,
                            translation_fraction_p05,
                            learned_activation_fraction,
                            learned_use_fraction,
                        ) = render_jetsonstab(
                            input_path, temporary_output, config, args.max_frames, args.codec,
                            args.foreground_guard,
                        )
                        row.update(
                            frames=frames,
                            processing_fps=processing_fps,
                            minimum_valid_pixel_ratio=minimum_valid,
                            risk_activation_fraction=risk_activation,
                            risk_retention_p05=risk_retention_p05,
                            risk_score_p95=risk_score_p95,
                            gate_activation_fraction=gate_activation_fraction,
                            gate_retention_p05=gate_retention_p05,
                            turn_speed_p95_dps=turn_speed_p95_dps,
                            crop_pressure_p95=crop_pressure_p95,
                            estimate_acceptance_fraction=estimate_acceptance_fraction,
                            crop_fraction_p05=crop_fraction_p05,
                            uniform_fraction_p05=uniform_fraction_p05,
                            rotation_fraction_p05=rotation_fraction_p05,
                            translation_fraction_p05=translation_fraction_p05,
                            learned_activation_fraction=learned_activation_fraction,
                            learned_use_fraction=learned_use_fraction,
                        )
                    elif args.method in {"reencode", "fixed-zoom"}:
                        zoom = config.crop.min_zoom if args.method == "fixed-zoom" else 1.0
                        frames, processing_fps = render_control(
                            input_path,
                            temporary_output,
                            args.max_frames,
                            args.codec,
                            zoom,
                        )
                        row.update(frames=frames, processing_fps=processing_fps)
                    temporary_output.replace(output_path)
            row["output"] = str(output_path)
        except Exception as error:
            row.update(status="failed", error=str(error), output=str(output_path))
            if args.fail_fast:
                raise
        rows.append(row)
        write_manifest(rendered_manifest, rows)
    metadata = {
        "source_manifest": str(manifest),
        "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "method": args.method,
        "config": str(Path(args.config).resolve()) if config else None,
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
        if config else None,
        "overrides": args.set,
        "effective_config": config_dict(config) if config else None,
        "effective_config_sha256": hashlib.sha256(
            json.dumps(config_dict(config), sort_keys=True).encode("utf-8")
        ).hexdigest()
        if config
        else None,
        "max_frames": args.max_frames,
        "codec": args.codec,
        "foreground_guard": args.foreground_guard,
    }
    metadata_path = output_dir / "metadata.json"
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_metadata.replace(metadata_path)
    print(f"Rendered manifest: {rendered_manifest}")
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit("one or more videos failed; see manifest.csv")


if __name__ == "__main__":
    main()

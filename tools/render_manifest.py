#!/usr/bin/env python3
"""Render a video manifest with a named stabilization method, resumably."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from jetson_stabilizer.config import load_config
from jetson_stabilizer.core import VideoStabilizer


FIELDS = [
    "id", "input", "output", "reference", "split", "category", "method",
    "status", "error", "frames", "processing_fps",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument(
        "--method",
        choices=["identity", "reference", "legacy", "tinystab", "jetsonstab"],
        required=True,
    )
    parser.add_argument("--config", default="configs/jetson_nano.yaml")
    parser.add_argument("--weights", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="process only the first N rows")
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def resolve(value: str, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def render_jetsonstab(input_path, output_path, config, max_frames, codec):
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
    stabilizer = VideoStabilizer(local_config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"could not create output with codec {codec!r}")
    frames = 0
    started = perf_counter()
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            result = stabilizer.process(frame, 1.0 / max(fps, 1.0))
            writer.write(result.frame)
            frames += 1
            if max_frames and frames >= max_frames:
                break
    finally:
        writer.release()
        capture.release()
    if not frames:
        raise RuntimeError("input contained no readable frames")
    return frames, frames / max(perf_counter() - started, 1e-9)


def render_legacy(input_path, output_path, args, max_frames, codec):
    """Render the repository's pre-JetsonStab additive-trajectory baseline."""
    from opencv_methods import jetson_stabilization as legacy

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("could not open input")
    ok, previous = capture.read()
    if not ok or previous is None:
        capture.release()
        raise RuntimeError("input contained no readable frames")
    height, width = previous.shape[:2]
    fps = capture.get(cv2.CAP_PROP_FPS) or args.fps
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"could not create output with codec {codec!r}")
    window = max(2, round(fps * args.smoothing_seconds))
    sigma = max(1.0, window / 2.5)
    history = deque([np.zeros(3, dtype=np.float32)], maxlen=window)
    trajectory = np.zeros(3, dtype=np.float32)
    previous_gray, previous_scale = legacy.estimate_gray(
        previous, args.estimate_width, args.estimate_height
    )
    mask = (
        legacy.feature_mask(previous_gray, args.center_ignore_fraction)
        if args.background_mask else None
    )
    previous_points = legacy.detect_features(previous_gray, mask)
    zoom = args.zoom
    writer.write(
        cv2.warpAffine(
            previous,
            legacy.warp_matrix(np.zeros(3), width, height, zoom),
            (width, height),
            flags=legacy.warp_interpolation_flag(args.warp_interpolation),
            borderMode=cv2.BORDER_REPLICATE,
        )
    )
    frames = 1
    started = perf_counter()
    try:
        while not max_frames or frames < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            current_gray, current_scale = legacy.estimate_gray(
                frame, args.estimate_width, args.estimate_height
            )
            motion, previous_points, _, _, _ = legacy.estimate_motion(
                previous_gray,
                current_gray,
                previous_points,
                min(previous_scale, current_scale),
                args,
            )
            trajectory += motion
            history.append(trajectory.copy())
            correction = legacy.clamp_correction(
                legacy.smooth_trajectory(history, sigma) - trajectory
            )
            if args.adaptive_zoom:
                target = min(
                    args.max_zoom,
                    max(args.zoom, legacy.required_zoom_for_correction(correction, width, height)),
                )
                if target >= zoom:
                    zoom = target
                else:
                    zoom = args.zoom_smoothing * zoom + (1.0 - args.zoom_smoothing) * target
            else:
                zoom = args.zoom
            writer.write(
                cv2.warpAffine(
                    frame,
                    legacy.warp_matrix(correction, width, height, zoom),
                    (width, height),
                    flags=legacy.warp_interpolation_flag(args.warp_interpolation),
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
            previous_gray = current_gray
            previous_scale = current_scale
            frames += 1
    finally:
        writer.release()
        capture.release()
    return frames, frames / max(perf_counter() - started, 1e-9)


def render_tinystab(input_path, output_path, weights, device, max_frames, codec):
    from TinyStab.main import TinyStab, TinyStabConfig

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("could not open input")
    ok, previous = capture.read()
    if not ok or previous is None:
        capture.release()
        raise RuntimeError("input contained no readable frames")
    height, width = previous.shape[:2]
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"could not create output with codec {codec!r}")
    configuration = TinyStabConfig(device=device)
    stabilizer = TinyStab(weights, configuration)
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    writer.write(previous)
    frames = 1
    started = perf_counter()
    try:
        while not max_frames or frames < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            writer.write(stabilizer.stabilize(previous_gray, current_gray, frame))
            previous_gray = current_gray
            frames += 1
    finally:
        writer.release()
        capture.release()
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
    if args.limit:
        entries = entries[: args.limit]
    config = load_config(args.config) if args.method == "jetsonstab" else None
    legacy_config = None
    if args.method == "legacy":
        from opencv_methods.jetson_stabilization import load_config as load_legacy_config
        legacy_config = load_legacy_config(args.config)
    cv2.setNumThreads(config.runtime.cv_threads if config else 1)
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
                if output_path.is_file() and not args.overwrite:
                    capture = cv2.VideoCapture(str(output_path))
                    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                    capture.release()
                    if frames <= 0:
                        raise RuntimeError("existing output is unreadable; use --overwrite")
                    row.update(frames=frames, processing_fps="")
                elif args.method == "jetsonstab":
                    frames, processing_fps = render_jetsonstab(
                        input_path, output_path, config, args.max_frames, args.codec
                    )
                    row.update(frames=frames, processing_fps=processing_fps)
                elif args.method == "tinystab":
                    if not args.weights:
                        raise RuntimeError("--weights is required for TinyStab")
                    frames, processing_fps = render_tinystab(
                        input_path, output_path, args.weights, args.device,
                        args.max_frames, args.codec,
                    )
                    row.update(frames=frames, processing_fps=processing_fps)
                else:
                    frames, processing_fps = render_legacy(
                        input_path, output_path, legacy_config, args.max_frames, args.codec
                    )
                    row.update(frames=frames, processing_fps=processing_fps)
            row["output"] = str(output_path)
        except Exception as error:
            row.update(status="failed", error=str(error), output=str(output_path))
            if args.fail_fast:
                raise
        rows.append(row)
    rendered_manifest = output_dir / "manifest.csv"
    with rendered_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)
    metadata = {
        "source_manifest": str(manifest),
        "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "method": args.method,
        "config": str(Path(args.config).resolve()) if (config or legacy_config) else None,
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
        if (config or legacy_config) else None,
        "max_frames": args.max_frames,
        "codec": args.codec,
        "weights": str(Path(args.weights).resolve()) if args.weights else None,
        "weights_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest()
        if args.weights else None,
        "device": args.device if args.method == "tinystab" else None,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Rendered manifest: {rendered_manifest}")
    if any(row["status"] != "ok" for row in rows):
        raise SystemExit("one or more videos failed; see manifest.csv")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Measure source-backed output coverage from rendered stabilization videos."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from jetson_stabilizer.benchmarking.paper_metrics import (
    EvaluatorConfig,
    IndependentHomographyEstimator,
    geometric_coverage,
)


FIELDS = [
    "id", "split", "category", "method", "input", "output", "status", "error",
    "frames", "registration_fraction", "valid_output_ratio_mean",
    "valid_output_ratio_min", "valid_output_ratio_p05", "retained_source_ratio_mean",
    "retained_source_ratio_min", "retained_source_ratio_p05",
]
METRICS = FIELDS[9:]


def resolve(value, base):
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def evaluate(input_path, output_path, config, max_frames=0):
    source = cv2.VideoCapture(str(input_path))
    destination = cv2.VideoCapture(str(output_path))
    if not source.isOpened() or not destination.isOpened():
        source.release(); destination.release()
        raise RuntimeError("could not open input/output pair")
    estimator = IndependentHomographyEstimator(config)
    valid_values = []
    retained_values = []
    attempts = 0
    frames = 0
    try:
        while True:
            source_ok, source_frame = source.read()
            destination_ok, destination_frame = destination.read()
            if not source_ok or not destination_ok or source_frame is None or destination_frame is None:
                break
            if frames % config.spatial_stride == 0:
                attempts += 1
                registration = estimator.estimate(source_frame, destination_frame)
                if registration is not None:
                    valid, retained = geometric_coverage(
                        registration.homography,
                        (source_frame.shape[1], source_frame.shape[0]),
                        (destination_frame.shape[1], destination_frame.shape[0]),
                    )
                    valid_values.append(valid)
                    retained_values.append(retained)
            frames += 1
            if max_frames and frames >= max_frames:
                break
    finally:
        source.release(); destination.release()
    if not valid_values:
        raise RuntimeError("no same-frame registrations succeeded")
    return {
        "frames": frames,
        "registration_fraction": len(valid_values) / max(attempts, 1),
        "valid_output_ratio_mean": float(np.mean(valid_values)),
        "valid_output_ratio_min": float(np.min(valid_values)),
        "valid_output_ratio_p05": float(np.percentile(valid_values, 5)),
        "retained_source_ratio_mean": float(np.mean(retained_values)),
        "retained_source_ratio_min": float(np.min(retained_values)),
        "retained_source_ratio_p05": float(np.percentile(retained_values, 5)),
    }


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", default="")
    parser.add_argument("--estimate-width", type=int, default=640)
    parser.add_argument("--spatial-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    manifest = Path(args.manifest).resolve()
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "per_video.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))
    existing = {}
    if args.resume and output_csv.is_file():
        with output_csv.open(newline="", encoding="utf-8") as handle:
            existing = {row["id"]: row for row in csv.DictReader(handle) if row["status"] == "ok"}
    rows_by_id = dict(existing)
    config = EvaluatorConfig(
        estimate_width=args.estimate_width,
        spatial_stride=max(args.spatial_stride, 1),
    )
    for index, entry in enumerate(entries, start=1):
        if entry["id"] in existing:
            print(f"[{index}/{len(entries)}] {entry['id']} (cached)", flush=True)
            continue
        print(f"[{index}/{len(entries)}] {entry['id']}", flush=True)
        row = {
            "id": entry["id"], "split": entry["split"], "category": entry["category"],
            "method": args.method or entry.get("method", "unknown"),
            "input": entry["input"], "output": entry["output"], "status": "ok", "error": "",
        }
        try:
            row.update(evaluate(
                resolve(entry["input"], manifest.parent),
                resolve(entry["output"], manifest.parent), config, args.max_frames,
            ))
        except Exception as error:
            row["status"] = "failed"; row["error"] = str(error)
            if args.fail_fast:
                raise
        rows_by_id[entry["id"]] = row
        write_rows(output_csv, [rows_by_id[e["id"]] for e in entries if e["id"] in rows_by_id])
    rows = [rows_by_id[e["id"]] for e in entries if e["id"] in rows_by_id]
    successful = [row for row in rows if row["status"] == "ok"]
    summary = {"videos_total": len(rows), "videos_successful": len(successful)}
    rng = np.random.default_rng(2026)
    for metric in METRICS:
        values = np.asarray([float(row[metric]) for row in successful])
        draws = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
        summary[metric] = {
            "mean": float(np.mean(values)), "median": float(np.median(values)),
            "bootstrap_mean_ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if len(successful) != len(rows):
        raise SystemExit("one or more videos failed")


if __name__ == "__main__":
    main()

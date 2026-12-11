"""Compare a frozen stabilizer with zoom-only controls on the same decoded frames."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from jetson_stabilizer.benchmarking.paper.paper_metrics import (
    EvaluatorConfig, IndependentHomographyEstimator, _open_video, camera_path,
    composed_similarity_path, geometric_coverage, high_frequency_path_components,
    high_frequency_path_rms, local_composed_path_metrics, motion_shock_p95_px,
)
from jetson_stabilizer.benchmarking.research_cycle import ROOT, sha, verify, write_json
from jetson_stabilizer.causal_global_stabilization.pipeline import StabilizationPipeline
from jetson_stabilizer.config import apply_overrides, config_dict, load_config


ZOOMS = (("108", 1.08), ("104", 1.04))
ARMS = ("raw", "zoom_only_108", "zoom_only_104", "stabilized_108", "stabilized_104")
EVENTS = ("rejected", "phase", "crop_fraction_below_095", "reset")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_path(path, fps, size):
    translation, rotation = high_frequency_path_components(path, fps)
    return {"hf": high_frequency_path_rms(path, fps), "translation_hf": translation,
            "rotation_hf": rotation, "shock_p95_px": motion_shock_p95_px(path, size)}


def reduction(before, after, floor=1e-8):
    return 100 * (1 - after / before) if np.isfinite(before) and before > floor else float("nan")


def event_summary(identifier, arm, path, telemetry, fps, size):
    if path is None:
        return [], []
    acceleration = np.diff(path, n=2, axis=0) * [1, 1, .5] * np.hypot(*size)
    shocks = np.linalg.norm(acceleration, axis=1)
    nearby = []
    for index, shock in enumerate(shocks, start=2):
        records = telemetry[index - 2:index + 1]
        flags = {event: any(row[event] for row in records) for event in EVENTS}
        current = telemetry[index]
        nearby.append({"id": identifier, "arm": arm, "frame": index, "time_s": index / fps,
                       "shock_px": float(shock), "motion_method": current["motion_method"],
                       "confidence": current["confidence"], "crop_fraction": current["crop_fraction"],
                       "temporal_registration_complete": current["temporal_registration_complete"]
                       and telemetry[index - 1]["temporal_registration_complete"], **flags})
    # Camera path estimates are interpolated on missing registrations. Exclude
    # those transitions from the event attribution denominator.
    observed = [row for row in nearby if row["temporal_registration_complete"]]
    if not observed:
        return nearby, []
    cutoff = float(np.percentile([row["shock_px"] for row in observed], 95))
    top = [row for row in observed if row["shock_px"] >= cutoff]
    return nearby, [
        {"id": identifier, "arm": arm, "event": event, "observed": len(observed),
         "top": len(top), "observed_with_event": sum(row[event] for row in observed),
         "top_with_event": sum(row[event] for row in top)} for event in EVENTS
    ]


def score_clip(task):
    identifier, video, config_path, overrides = task
    cv2.setNumThreads(1)
    capture = _open_video(video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS for {video}")
    config = load_config(config_path)
    config.capture.fps = fps
    methods = {}
    for label, zoom in ZOOMS:
        variant = deepcopy(config)
        apply_overrides(variant, [f"crop.min_zoom={zoom}", *overrides])
        methods[f"stabilized_{label}"] = StabilizationPipeline(variant)
    estimator = IndependentHomographyEstimator(EvaluatorConfig())
    previous = {}
    transforms = {arm: [] for arm in ARMS}
    spatial = {arm: [] for arm in ARMS}
    telemetry = {arm: [] for arm in methods}
    digests = {arm: hashlib.sha256() for arm in ARMS}
    frames = 0
    zoom_warps = {}
    try:
        while True:
            ok, raw = capture.read()
            if not ok or raw is None:
                break
            size = (raw.shape[1], raw.shape[0])
            if frames == 0:
                center = (size[0] / 2, size[1] / 2)
                zoom_warps = {label: cv2.getRotationMatrix2D(center, 0., zoom)
                              for label, zoom in ZOOMS}
            images = {"raw": raw}
            images.update({f"zoom_only_{label}": cv2.warpAffine(
                raw, warp, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                for label, warp in zoom_warps.items()})
            for arm, pipeline in methods.items():
                cv2.setRNGSeed(2026 + frames)
                result = pipeline.process(raw, 1 / fps)
                images[arm] = result.frame
                motion = result.motion
                telemetry[arm].append({
                    "motion_method": motion.method, "confidence": motion.confidence,
                    "crop_fraction": result.correction_fraction,
                    "rejected": not motion.accepted and frames != 0,
                    "phase": motion.method.split("-")[-1] == "phase",
                    "crop_fraction_below_095": result.correction_fraction < .95,
                    "reset": result.reset and frames != 0,
                })
            described = {arm: estimator.describe(image) for arm, image in images.items()}
            for arm, image in images.items():
                digests[arm].update(image.tobytes())
                if frames:
                    cv2.setRNGSeed(100000 + frames)
                    step = estimator.match(previous[arm], described[arm])
                    transforms[arm].append(step)
                    if arm in telemetry:
                        telemetry[arm][-1]["temporal_registration_complete"] = step is not None
                if arm != "raw" and frames % 5 == 0:
                    cv2.setRNGSeed(200000 + frames)
                    match = estimator.match(described["raw"], described[arm])
                    if match is not None:
                        coverage, retained = geometric_coverage(match.homography, size, size)
                        spatial[arm].append((coverage, retained))
            previous = described
            frames += 1
    finally:
        capture.release()
    if frames < 12:
        raise ValueError(f"Only {frames} frames in {video}")
    composed = {arm: composed_similarity_path(steps, size) for arm, steps in transforms.items()}
    legacy = {arm: camera_path(steps, size) for arm, steps in transforms.items()}
    rows, frame_rows, event_rows = [], [], []
    raw_stats = summarize_path(composed["raw"], fps, size)
    raw_legacy = high_frequency_path_rms(legacy["raw"], fps)
    # Frame-local composition (no lever arm); added 2026-12-01 beside the
    # unchanged global composed columns.
    local = {arm: local_composed_path_metrics(steps, size, fps) for arm, steps in transforms.items()}
    for arm in ARMS:
        comp = summarize_path(composed[arm], fps, size)
        coverage = np.array(spatial[arm]).reshape(-1, 2)
        rows.append({
            "id": identifier, "arm": arm, "frames": frames, "fps": fps,
            "temporal_registration": float(np.mean([step is not None for step in transforms[arm]])),
            "spatial_samples": len(coverage),
            "valid_output_area_mean": float(coverage[:, 0].mean()) if len(coverage) else 1. if arm == "raw" else float("nan"),
            "retained_source_area_mean": float(coverage[:, 1].mean()) if len(coverage) else 1. if arm == "raw" else float("nan"),
            "legacy_hf_reduction_percent": reduction(raw_legacy, high_frequency_path_rms(legacy[arm], fps)),
            **{f"composed_{key}_reduction_percent": reduction(raw_stats[key], comp[key])
               for key in ("hf", "translation_hf", "rotation_hf")},
            **{f"local_{key}_reduction_percent": reduction(local["raw"][key], local[arm][key])
               for key in ("hf", "translation_hf", "rotation_hf")},
            "local_shock_p95_px": local[arm]["shock_p95_px"],
            **comp, "pixel_stream_sha256": digests[arm].hexdigest(),
        })
        if arm in methods:
            telemetry[arm][0]["temporal_registration_complete"] = True
            timeline, events = event_summary(identifier, arm, composed[arm], telemetry[arm], fps, size)
            frame_rows.extend(timeline)
            event_rows.extend(events)
    return rows, frame_rows, event_rows


def save_summary(path, rows, event_rows):
    report = ["# Frozen video audit", "",
              "All arms received the same decoded frames. Frames were scored in memory. "
              "Spatial metrics were sampled every five frames. Scores use independent ORB registrations.",
              "The composed path chains local similarities projected from each temporal homography.", "",
              "| Group | Arm | Clips | Legacy HF % | Composed HF % | Translation HF % | "
              "Rotation HF % | Shock p95 px | Retained area % |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    groups = sorted({row["id"].split("/")[0] for row in rows})
    metrics = ("legacy_hf_reduction_percent", "composed_hf_reduction_percent",
               "composed_translation_hf_reduction_percent", "composed_rotation_hf_reduction_percent",
               "shock_p95_px", "retained_source_area_mean")
    for group in groups:
        for arm in ARMS:
            subset = [row for row in rows if row["arm"] == arm and row["id"].startswith(group + "/")]
            values = [np.array([row[key] for row in subset]) for key in metrics]
            means = [float(value[np.isfinite(value)].mean()) if np.any(np.isfinite(value)) else np.nan
                     for value in values]
            means[-1] *= 100
            report.append(f"| {group} | {arm} | {len(subset)} | " +
                          " | ".join(f"{value:.3f}" for value in means) + " |")
    report += ["", "## Event overlap", "",
               "Top shocks are the highest 5% within each clip and arm. An event can occur on "
               "any of the three frames used to calculate each second difference.", "",
               "| Arm | Event | All measured windows | Top shock windows |",
               "|---|---|---:|---:|"]
    for arm in ("stabilized_108", "stabilized_104"):
        for event in EVENTS:
            subset = [row for row in event_rows if row["arm"] == arm and row["event"] == event]
            def rate(numerator, denominator):
                total = sum(row[denominator] for row in subset)
                return f"{sum(row[numerator] for row in subset) / total:.1%}" if total else "n/a"
            report.append(f"| {arm} | {event} | {rate('observed_with_event', 'observed')} | "
                          f"{rate('top_with_event', 'top')} |")
    path.write_text("\n".join(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", nargs=2, action="append", metavar=("ID", "PATH"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    snapshot, output = args.snapshot.resolve(), args.output.resolve()
    videos = [(identifier, Path(path).resolve(strict=True)) for identifier, path in args.video]
    if len({identifier for identifier, _ in videos}) != len(videos):
        parser.error("Each clip needs a distinct ID")
    if args.workers < 1 or any(value.split("=", 1)[0] == "crop.min_zoom" for value in args.override):
        parser.error("Use a positive worker count and retain the declared zoom arms")
    verify(snapshot)
    source = snapshot / "source"
    if ROOT != source:
        command = [sys.executable, "-m", __spec__.name, "--snapshot", str(snapshot),
                   "--output", str(output), "--workers", str(args.workers)]
        for identifier, video in videos:
            command += ["--video", identifier, str(video)]
        for value in args.override:
            command += ["--override", value]
        raise SystemExit(subprocess.run(command, cwd=source, env=dict(os.environ, PYTHONPATH=str(source)),
                                        check=False).returncode)
    output.mkdir(parents=True, exist_ok=False)
    config_path = snapshot / "effective_config.yaml"
    request = {"status": "running", "snapshot_sha256": sha(snapshot / "freeze.json"),
               "effective_config": config_dict(load_config(config_path)), "overrides": args.override,
               "videos": [{"id": identifier, "path": str(video), "sha256": sha(video)}
                          for identifier, video in videos], "opencv": cv2.__version__,
               "scope": "same-frame unencoded benchmark; corpus role belongs to the recorded input manifest"}
    write_json(output / "request.json", request)
    try:
        tasks = [(identifier, video, config_path, args.override) for identifier, video in videos]
        scores, timelines, events = [], [], []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for index, (clip, timeline, attribution) in enumerate(executor.map(score_clip, tasks), start=1):
                scores.extend(clip)
                timelines.extend(timeline)
                events.extend(attribution)
                write_csv(output / "per_video.csv", scores)
                print(f"{index}/{len(videos)} {clip[0]['id']}", flush=True)
        if timelines:
            write_csv(output / "frame_events.csv", timelines)
        if events:
            write_csv(output / "event_counts.csv", events)
        save_summary(output / "report.md", scores, events)
        request.update(status="complete",
                       artifact_sha256={path.name: sha(path) for path in output.iterdir()
                                        if path.name != "request.json"})
    except BaseException as error:
        request.update(status="failed", error=str(error) or type(error).__name__)
        raise
    finally:
        write_json(output / "request.json", request)


if __name__ == "__main__":
    main()

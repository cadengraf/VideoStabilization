"""Run resumable QuickRotation ablations against the completed quality_v2 run.

Run ``python ablate_quality.py``. Existing baseline and quality_v2 scores are
reused; each selected variant is rendered and scored once. No markdown output.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2

from evaluate_dataset import METRICS, read_scores, run_module
from jetson_stabilizer.config import profile_path
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


@dataclass(frozen=True)
class Variant:
    method: str = "jetsonstab"
    guard: bool = True
    overrides: tuple[str, ...] = ()


VARIANTS = {
    "reencode": Variant(method="reencode", guard=False),
    "guard_off": Variant(guard=False),
    "guard_relaxed": Variant(overrides=(
        "foreground.minimum_cells=4",
        "foreground.minimum_columns=2",
        "foreground.maximum_cell_fraction=0.60",
        "foreground.minimum_tile_votes=3",
        "foreground.tile_vote_margin=1",
    )),
    "guard_bypass": Variant(overrides=(
        "foreground.strong_consensus_bypass_enabled=true",
    )),
    "no_predictor": Variant(overrides=(
        "smoothing.predictive_enabled=false",
    )),
    "no_intent_window": Variant(overrides=(
        "smoothing.intent_window_enabled=false",
    )),
    "no_fill_pixels": Variant(overrides=(
        "crop.temporal_fill_render=false",
    )),
    "fixed_zoom": Variant(overrides=(
        "crop.adaptive=false",
    )),
    "no_persistence": Variant(overrides=(
        "motion.persist_features=false",
    )),
    "no_balanced_ransac": Variant(overrides=(
        "motion.balanced_ransac=false",
    )),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, default=None,
                        help="completed evaluate_dataset.py quality_v2 run")
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "results" / "ablations" / "quickrotation-v2")
    parser.add_argument("--variants", default=",".join(VARIANTS),
                        help="comma-separated variant names; default runs all")
    parser.add_argument("--workers", type=int, default=1,
                        help="metric evaluation workers")
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_reference(path: Path) -> bool:
    comparison = path / "comparison.json"
    baseline = path / "baseline" / "metrics" / "per_video.csv"
    candidate = path / "quality" / "metrics" / "per_video.csv"
    if not (comparison.is_file() and baseline.is_file() and candidate.is_file()):
        return False
    try:
        info = json.loads(comparison.read_text(encoding="utf-8"))
        return bool(
            info.get("dataset") == "motionstab"
            and info.get("category") == "QuickRotation"
            and info.get("candidate_profile") == "quality_v2"
            and info.get("max_frames") == 0
            and info.get("videos") == 44
        )
    except (ValueError, OSError):
        return False


def reference_run(requested: Path | None) -> Path:
    if requested is not None:
        path = requested.expanduser().resolve()
        if not completed_reference(path):
            raise SystemExit("--reference-run must point to a complete 44-video QuickRotation quality_v2 run")
        return path
    root = REPO_ROOT / "results" / "quality-evaluation"
    matches = sorted((path for path in root.glob("motionstab-*") if completed_reference(path)), reverse=True)
    if not matches:
        raise SystemExit("No completed quality_v2 QuickRotation run found. Run evaluate_dataset.py first.")
    return matches[0]


def validate_reference(path: Path) -> tuple[Path, dict, dict, dict[str, int]]:
    manifest = path / "source_manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 44 or any(row["category"] != "QuickRotation" for row in rows):
        raise SystemExit("Reference manifest must contain all 44 QuickRotation videos")
    for folder, profile in (("baseline", "jetson"), ("quality", "quality_v2")):
        meta_path = path / folder / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("source_manifest_sha256") != sha256(manifest)
            or meta.get("config_sha256") != sha256(profile_path(profile))
            or meta.get("overrides") != []
            or meta.get("max_frames") != 0
            or not meta.get("foreground_guard")
        ):
            raise SystemExit(f"Reference {folder} settings differ from the installed profile")
    baseline = read_scores(path / "baseline" / "metrics" / "per_video.csv")
    candidate = read_scores(path / "quality" / "metrics" / "per_video.csv")
    with (path / "baseline" / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        expected_frames = {row["id"]: int(row["frames"]) for row in csv.DictReader(handle)}
    ids = {row["id"] for row in rows}
    if set(baseline) != ids or set(candidate) != ids or set(expected_frames) != ids:
        raise SystemExit("Reference scores do not match all 44 manifest videos")
    return manifest, baseline, candidate, expected_frames


def paired_score(candidate: dict, reference: dict, key: str, seed: int) -> dict:
    names = sorted(reference)
    old = np.asarray([float(reference[name][key]) for name in names])
    new = np.asarray([float(candidate[name][key]) for name in names])
    good = np.isfinite(old) & np.isfinite(new)
    if not np.any(good):
        raise RuntimeError(f"No paired scores for {key}")
    delta = new[good] - old[good]
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(5000, len(delta)), replace=True)
    lower, upper = np.percentile(draws.mean(axis=1), (2.5, 97.5))
    return {
        "mean": float(new[good].mean()),
        "reference_mean": float(old[good].mean()),
        "paired_delta": float(delta.mean()),
        "paired_ci95": [float(lower), float(upper)],
        "videos": int(good.sum()),
    }


def verify_existing_variant(output: Path, manifest: Path, variant: Variant) -> None:
    request = {
        "source_manifest_sha256": sha256(manifest),
        "method": variant.method,
        "config_sha256": sha256(profile_path("quality_v2")) if variant.method == "jetsonstab" else None,
        "overrides": list(variant.overrides),
        "max_frames": 0,
        "foreground_guard": variant.guard,
    }
    request_path = output / "ablation_request.json"
    if request_path.exists():
        if json.loads(request_path.read_text(encoding="utf-8")) != request:
            raise SystemExit(f"{output} was started with different settings; use a new --output-dir")
    elif (output / "videos").exists():
        raise SystemExit(f"{output} has videos without ablation settings; use a new --output-dir")
    else:
        output.mkdir(parents=True, exist_ok=True)
        request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    meta_path = output / "metadata.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if any(meta.get(key) != value for key, value in request.items()):
        raise SystemExit(f"{output} was rendered with different settings; use a new --output-dir")


def render_and_score(name: str, variant: Variant, manifest: Path,
                     output: Path, workers: int, expected_frames: dict[str, int]) -> dict:
    rendered = output / name
    verify_existing_variant(rendered, manifest, variant)
    for identifier, expected in expected_frames.items():
        video = rendered / "videos" / f"{identifier}.mp4"
        if not video.exists():
            continue
        capture = cv2.VideoCapture(str(video))
        actual = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
        capture.release()
        if actual != expected:
            print(f"  Re-rendering incomplete {identifier}: {actual}/{expected} frames", flush=True)
            video.unlink()
    command = [str(manifest), "--method", variant.method,
               "--output-dir", str(rendered), "--fail-fast"]
    if variant.method == "jetsonstab":
        command += ["--config", str(profile_path("quality_v2"))]
    if variant.guard:
        command += ["--foreground-guard"]
    for override in variant.overrides:
        command += ["--set", override]
    run_module("jetson_stabilizer.benchmarking.paper.render_manifest", *command)
    metrics = rendered / "metrics"
    run_module(
        "jetson_stabilizer.benchmarking.paper.paper_metrics",
        str(rendered / "manifest.csv"), "--output-dir", str(metrics),
        "--method", name, "--workers", str(workers), "--resume", "--fail-fast",
    )
    return read_scores(metrics / "per_video.csv")


def save_results(output: Path, detail: dict) -> None:
    json_tmp = output / "summary.json.tmp"
    json_tmp.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
    json_tmp.replace(output / "summary.json")
    rows = []
    for name, variant in detail["variants"].items():
        for key, scores in variant["metrics"].items():
            vs_baseline = scores["vs_jetson"]
            vs_quality = scores["vs_quality_v2"]
            rows.append({
                "variant": name, "metric": key, "mean": vs_baseline["mean"],
                "delta_vs_jetson": vs_baseline["paired_delta"],
                "ci95_vs_jetson_low": vs_baseline["paired_ci95"][0],
                "ci95_vs_jetson_high": vs_baseline["paired_ci95"][1],
                "delta_vs_quality_v2": vs_quality["paired_delta"],
                "ci95_vs_quality_v2_low": vs_quality["paired_ci95"][0],
                "ci95_vs_quality_v2_high": vs_quality["paired_ci95"][1],
                "videos": vs_baseline["videos"],
            })
    csv_tmp = output / "summary.csv.tmp"
    with csv_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "variant", "metric", "mean", "delta_vs_jetson", "ci95_vs_jetson_low",
            "ci95_vs_jetson_high", "delta_vs_quality_v2", "ci95_vs_quality_v2_low",
            "ci95_vs_quality_v2_high", "videos",
        ))
        writer.writeheader()
        writer.writerows(rows)
    csv_tmp.replace(output / "summary.csv")


def main() -> int:
    use_project_environment()
    args = arguments()
    names = [name.strip() for name in args.variants.split(",") if name.strip()]
    if not names or len(names) != len(set(names)) or any(name not in VARIANTS for name in names):
        raise SystemExit(f"--variants must use unique names from: {', '.join(VARIANTS)}")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    reference = reference_run(args.reference_run)
    source_manifest, baseline, quality_v2, expected_frames = validate_reference(reference)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "source_manifest.csv"
    if manifest.exists():
        if manifest.read_bytes() != source_manifest.read_bytes():
            raise SystemExit("Output directory contains a different video manifest")
    else:
        shutil.copyfile(source_manifest, manifest)
    print(f"Reusing 44-video baseline and quality_v2 scores from {reference}", flush=True)
    summary_path = output / "summary.json"
    detail = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"reference_run": str(reference), "variants": {}}
    )
    if detail.get("reference_run") != str(reference):
        raise SystemExit("Output directory was compared with a different reference run")
    for name in names:
        print(f"\nAblation: {name}", flush=True)
        scores = render_and_score(name, VARIANTS[name], manifest, output, args.workers, expected_frames)
        if set(scores) != set(baseline):
            raise RuntimeError(f"{name} did not score the same 44 videos")
        detail["variants"][name] = {"settings": list(VARIANTS[name].overrides), "metrics": {}}
        for key, label in METRICS.items():
            seed = zlib.crc32(f"{name}:{key}".encode("utf-8"))
            vs_baseline = paired_score(scores, baseline, key, seed)
            vs_quality = paired_score(scores, quality_v2, key, seed)
            detail["variants"][name]["metrics"][key] = {
                "vs_jetson": vs_baseline, "vs_quality_v2": vs_quality,
            }
            print(
                f"  {label}: {vs_baseline['mean']:.3f} | "
                f"vs jetson {vs_baseline['paired_delta']:+.3f} "
                f"[{vs_baseline['paired_ci95'][0]:+.3f}, {vs_baseline['paired_ci95'][1]:+.3f}] | "
                f"vs quality_v2 {vs_quality['paired_delta']:+.3f}",
                flush=True,
            )
        save_results(output, detail)
    print(f"Saved {output / 'summary.csv'} and {output / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

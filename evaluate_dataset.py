"""Compare the frozen and quality profiles on paired dataset videos.

Run `python evaluate_dataset.py` for MotionStab. Use `--dataset deepstab` only
after choosing settings on MotionStab.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from jetson_stabilizer.config import profile_path
from jetson_stabilizer.datasets import (
    inspect_deepstab,
    inspect_motionstab,
    require_deepstab,
    require_motionstab,
)
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


METRICS = {
    "independent_hf_reduction_percent": "HF reduction (%)",
    "rotation_hf_reduction_percent": "Rotation HF reduction (%)",
    "translation_hf_reduction_percent": "Translation HF reduction (%)",
    "fov_ratio_mean": "FOV ratio",
    "stability_score": "LF path ratio",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("motionstab", "deepstab"), default="motionstab")
    parser.add_argument("--category", default="", help="MotionStab category, e.g. QuickRotation")
    parser.add_argument("--dataset-root", type=Path, default=None, help="dataset directory if outside datasets/")
    parser.add_argument("--limit", type=int, default=0, help="first N videos; 0 means all")
    parser.add_argument("--max-frames", type=int, default=0, help="frames per video; 0 means all")
    parser.add_argument("--workers", type=int, default=1, help="metric evaluation processes")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--baseline-profile", default="jetson")
    parser.add_argument("--candidate-profile", default="quality")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="candidate-only config override; repeat for ablations")
    return parser.parse_args()


def source_rows(dataset_name: str, dataset_root: Path | None) -> list[dict[str, str]]:
    if dataset_name == "motionstab":
        dataset = (
            inspect_motionstab(dataset_root.expanduser().resolve())
            if dataset_root else require_motionstab()
        )
        if dataset is None:
            raise SystemExit("No paired MotionStab videos found in --dataset-root")
        rows = []
        for video in dataset.unstable_videos:
            category = video.parent.name
            identifier = f"{category}/{video.stem.removesuffix('-unstab')}"
            rows.append({
                "id": identifier,
                "input": str(video.resolve()),
                "reference": str(
                    video.with_name(video.name.replace("-unstab.mp4", "-stab.mp4")).resolve()
                ),
                "split": "tuning",
                "category": category,
            })
        return rows
    dataset = (
        inspect_deepstab(dataset_root.expanduser().resolve())
        if dataset_root else require_deepstab()
    )
    if dataset is None:
        raise SystemExit("No paired DeepStab videos found in --dataset-root")
    return [
        {
            "id": unstable.stem,
            "input": str(unstable),
            "reference": str(stable),
            "split": "heldout",
            "category": "DeepStab",
        }
        for unstable, stable in dataset.pairs
    ]


def run_module(module: str, *args: str) -> None:
    subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        cwd=REPO_ROOT,
        check=True,
    )


def read_scores(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    failed = [row["id"] for row in rows if row["status"] != "ok"]
    if failed:
        raise RuntimeError(f"Evaluation failed for {len(failed)} videos: {failed[:5]}")
    return {row["id"]: row for row in rows}


def compare(baseline_path: Path, candidate_path: Path) -> dict:
    baseline = read_scores(baseline_path)
    candidate = read_scores(candidate_path)
    if baseline.keys() != candidate.keys():
        raise RuntimeError("Baseline and candidate evaluated different videos")
    result = {"videos": len(baseline), "metrics": {}}
    rng = np.random.default_rng(2026)
    for key, label in METRICS.items():
        old = np.asarray([float(baseline[name][key]) for name in sorted(baseline)])
        new = np.asarray([float(candidate[name][key]) for name in sorted(baseline)])
        valid = np.isfinite(old) & np.isfinite(new)
        if not np.any(valid):
            raise RuntimeError(f"No valid paired values for {key}")
        differences = new[valid] - old[valid]
        draws = rng.choice(differences, size=(5000, len(differences)), replace=True)
        interval = np.percentile(draws.mean(axis=1), [2.5, 97.5])
        result["metrics"][key] = {
            "baseline_mean": float(old[valid].mean()),
            "candidate_mean": float(new[valid].mean()),
            "paired_delta_mean": float(differences.mean()),
            "paired_delta_ci95": interval.tolist(),
            "videos": int(valid.sum()),
        }
        print(
            f"{label}: baseline {old[valid].mean():.3f}, "
            f"quality {new[valid].mean():.3f}, "
            f"paired delta {differences.mean():+.3f} "
            f"[{interval[0]:+.3f}, {interval[1]:+.3f}]",
            flush=True,
        )
    return result


def main() -> int:
    use_project_environment()
    args = arguments()
    if args.limit < 0 or args.max_frames < 0 or args.workers < 1:
        raise SystemExit("limit and max-frames must be nonnegative; workers must be positive")
    if args.dataset == "deepstab" and args.category:
        raise SystemExit("--category applies to MotionStab only")
    rows = source_rows(args.dataset, args.dataset_root)
    if args.category:
        rows = [row for row in rows if row["category"] == args.category]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("No videos matched the requested dataset/category")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output_dir or REPO_ROOT / "results" / "quality-evaluation" / f"{args.dataset}-{timestamp}"
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "source_manifest.csv"
    if manifest.exists():
        with manifest.open(newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
        if existing != rows:
            raise SystemExit("Existing output directory has a different video manifest")
    else:
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("id", "input", "reference", "split", "category"))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Evaluating {len(rows)} paired videos; output: {output}", flush=True)
    scores = {}
    for name, profile in (("baseline", args.baseline_profile), ("quality", args.candidate_profile)):
        rendered = output / name
        selected_profile = profile_path(profile)
        overrides = args.set if name == "quality" else []
        metadata_path = rendered / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("config") != str(selected_profile.resolve())
                or metadata.get("config_sha256") != hashlib.sha256(selected_profile.read_bytes()).hexdigest()
                or metadata.get("overrides") != overrides
                or metadata.get("max_frames") != args.max_frames
            ):
                raise SystemExit(f"Existing {name} output uses different settings; choose a new --output-dir")
        command = [
            str(manifest), "--method", "jetsonstab", "--config", str(selected_profile),
            "--output-dir", str(rendered), "--foreground-guard", "--fail-fast",
            "--max-frames", str(args.max_frames),
        ]
        if name == "quality":
            for override in overrides:
                command += ["--set", override]
        run_module("jetson_stabilizer.benchmarking.paper.render_manifest", *command)
        metrics = rendered / "metrics"
        run_module(
            "jetson_stabilizer.benchmarking.paper.paper_metrics",
            str(rendered / "manifest.csv"), "--output-dir", str(metrics),
            "--method", name, "--workers", str(args.workers), "--fail-fast",
            "--resume",
            "--max-frames", str(args.max_frames),
        )
        scores[name] = metrics / "per_video.csv"
    summary = compare(scores["baseline"], scores["quality"])
    summary.update(dataset=args.dataset, category=args.category or "ALL", max_frames=args.max_frames,
                   baseline_profile=args.baseline_profile, candidate_profile=args.candidate_profile)
    summary["candidate_overrides"] = args.set
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved paired results: {output / 'comparison.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare foreground guard choices on MotionStab categories."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluate_dataset import read_scores, run_module, source_rows
from jetson_stabilizer.config import profile_path
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


VARIANTS = {
    "guard_off": (False, ()),
    "guard_default": (True, ()),
    "guard_strong_bypass": (True, ("foreground.strong_consensus_bypass_enabled=true",)),
    "guard_relaxed": (True, (
        "foreground.minimum_cells=4",
        "foreground.minimum_columns=2",
        "foreground.maximum_cell_fraction=0.60",
        "foreground.minimum_tile_votes=3",
        "foreground.tile_vote_margin=1",
    )),
}
METRICS = ("independent_hf_reduction_percent", "fov_ratio_mean", "stability_score")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", default="QuickRotation,Crowd,Parallax")
    parser.add_argument("--profile", default="quality_v2")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def summarize(scores: dict[str, dict[str, dict[str, str]]]) -> dict:
    def formatted(value: float | None, digits: int) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    output = {}
    all_ids = set.intersection(*(set(rows) for rows in scores.values()))
    categories = sorted({scores["guard_default"][name]["category"] for name in all_ids})
    for category in ("ALL", *categories):
        names = sorted(
            name for name in all_ids
            if category == "ALL" or scores["guard_default"][name]["category"] == category
        )
        output[category] = {}
        for variant, rows in scores.items():
            output[category][variant] = {}
            for metric in METRICS:
                values = np.asarray([float(rows[name][metric]) for name in names])
                values = values[np.isfinite(values)]
                output[category][variant][metric] = float(values.mean()) if len(values) else None
        print(f"{category}: {len(names)} videos", flush=True)
        for variant, metrics in output[category].items():
            print(
                f"  {variant}: HF {formatted(metrics['independent_hf_reduction_percent'], 2)}% | "
                f"FOV {formatted(metrics['fov_ratio_mean'], 3)} | "
                f"LF {formatted(metrics['stability_score'], 3)}",
                flush=True,
            )
    return output


def main() -> int:
    use_project_environment()
    args = arguments()
    if args.limit < 0 or args.max_frames < 0 or args.workers < 1:
        raise SystemExit("limit and max-frames must be nonnegative; workers must be positive")
    categories = {value.strip() for value in args.categories.split(",") if value.strip()}
    rows = [
        row for row in source_rows("motionstab", args.dataset_root)
        if row["category"] in categories
    ]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit("No videos matched --categories")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output_dir or REPO_ROOT / "results" / "guard-evaluation" / stamp
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "source_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "input", "reference", "split", "category"))
        writer.writeheader()
        writer.writerows(rows)

    scores = {}
    for name, (enabled, overrides) in VARIANTS.items():
        rendered = output / name
        command = [
            str(manifest), "--method", "jetsonstab", "--config", str(profile_path(args.profile)),
            "--output-dir", str(rendered), "--fail-fast", "--max-frames", str(args.max_frames),
        ]
        if enabled:
            command.append("--foreground-guard")
        for override in overrides:
            command += ["--set", override]
        run_module("jetson_stabilizer.benchmarking.paper.render_manifest", *command)
        metrics = rendered / "metrics"
        run_module(
            "jetson_stabilizer.benchmarking.paper.paper_metrics",
            str(rendered / "manifest.csv"), "--output-dir", str(metrics),
            "--method", name, "--workers", str(args.workers), "--fail-fast",
            "--max-frames", str(args.max_frames),
        )
        scores[name] = read_scores(metrics / "per_video.csv")
    summary = summarize(scores)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

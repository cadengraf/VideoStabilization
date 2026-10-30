"""Render a MotionStab zoom sweep and plot HF reduction against retained FOV."""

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


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="QuickRotation")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--zooms", default="1.00,1.02,1.04,1.06,1.08,1.10,1.12")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def score_point(manifest: Path, output: Path, name: str, profile: str,
                max_frames: int, workers: int, zoom: float | None) -> dict:
    rendered = output / name
    command = [
        str(manifest), "--method", "jetsonstab", "--config", str(profile_path(profile)),
        "--output-dir", str(rendered), "--foreground-guard", "--fail-fast",
        "--max-frames", str(max_frames),
    ]
    if zoom is not None:
        command += [
            "--set", "crop.adaptive=false",
            "--set", f"crop.min_zoom={zoom}",
            "--set", f"crop.max_zoom={max(zoom, 1.22)}",
            "--set", "crop.temporal_fill_zoom_cap=0",
        ]
    run_module("jetson_stabilizer.benchmarking.paper.render_manifest", *command)
    metrics = rendered / "metrics"
    run_module(
        "jetson_stabilizer.benchmarking.paper.paper_metrics",
        str(rendered / "manifest.csv"), "--output-dir", str(metrics),
        "--method", name, "--workers", str(workers), "--fail-fast",
        "--max-frames", str(max_frames),
    )
    scores = read_scores(metrics / "per_video.csv")
    hf = np.asarray([float(row["independent_hf_reduction_percent"]) for row in scores.values()])
    fov = np.asarray([float(row["fov_ratio_mean"]) for row in scores.values()])
    valid = np.isfinite(hf) & np.isfinite(fov)
    if not np.any(valid):
        raise RuntimeError(f"No valid HF/FOV scores for {name}")
    return {
        "name": name,
        "profile": profile,
        "zoom": zoom,
        "videos": int(valid.sum()),
        "hf_reduction_percent": float(hf[valid].mean()),
        "fov_ratio": float(fov[valid].mean()),
    }


def main() -> int:
    use_project_environment()
    args = arguments()
    if args.limit < 0 or args.max_frames < 0 or args.workers < 1:
        raise SystemExit("limit and max-frames must be nonnegative; workers must be positive")
    zooms = [float(value) for value in args.zooms.split(",")]
    if not zooms or any(not 1.0 <= value <= 2.0 for value in zooms):
        raise SystemExit("--zooms must be comma-separated values between 1 and 2")
    rows = source_rows("motionstab", args.dataset_root)
    rows = [row for row in rows if row["category"] == args.category]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit(f"No MotionStab videos in category {args.category!r}")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output_dir or REPO_ROOT / "results" / "zoom-curve" / f"{args.category}-{timestamp}"
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "source_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "input", "reference", "split", "category"))
        writer.writeheader()
        writer.writerows(rows)

    points = [
        score_point(manifest, output, "baseline", "jetson", args.max_frames, args.workers, None),
        score_point(manifest, output, "quality_v2", "quality_v2", args.max_frames, args.workers, None),
        score_point(manifest, output, "quality_v3", "quality_v3", args.max_frames, args.workers, None),
    ]
    for zoom in zooms:
        name = f"fixed_{zoom:.3f}".replace(".", "_")
        points.append(score_point(
            manifest, output, name, "quality_v2", args.max_frames, args.workers, zoom
        ))
    with (output / "curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=points[0].keys())
        writer.writeheader()
        writer.writerows(points)
    (output / "curve.json").write_text(json.dumps(points, indent=2) + "\n", encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise SystemExit("Install matplotlib to make the PNG; CSV and JSON are saved") from error
    fixed = [point for point in points if point["zoom"] is not None]
    fixed.sort(key=lambda point: point["zoom"])
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        [point["fov_ratio"] for point in fixed],
        [point["hf_reduction_percent"] for point in fixed],
        "o-", label="quality_v2, fixed zoom",
    )
    for point in fixed:
        axis.annotate(f"{point['zoom']:.2f}×", (point["fov_ratio"], point["hf_reduction_percent"]),
                      xytext=(4, 4), textcoords="offset points")
    for point in points[:3]:
        axis.scatter(point["fov_ratio"], point["hf_reduction_percent"], s=90, label=point["name"])
    axis.set(xlabel="FOV ratio (higher is better)", ylabel="HF reduction (%)",
             title=f"MotionStab {args.category}: HF versus FOV")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "hf_fov_curve.png", dpi=180)
    plt.close(fig)
    print(f"Saved {output / 'hf_fov_curve.png'} and {output / 'curve.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

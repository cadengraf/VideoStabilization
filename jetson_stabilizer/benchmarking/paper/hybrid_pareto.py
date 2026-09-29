"""Evaluate the unified XFeat/LK estimator's speed-quality Pareto curve."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from jetson_stabilizer.benchmarking.paper.study import implementation_sha256
from jetson_stabilizer.datasets import require_motionstab
from jetson_stabilizer.workflows import REPO_ROOT


XFEAT_BUDGETS = (64, 96, 128, 192, 256)
CONFIG = REPO_ROOT / "configs" / "jetson_risk_aware.yaml"


def run_module(module: str, *arguments: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", module, *map(str, arguments)],
        cwd=REPO_ROOT,
        check=False,
    )
    if completed.returncode:
        raise SystemExit(completed.returncode)


def mean_processing_fps(path: Path) -> float:
    return mean_manifest_field(path, "processing_fps")


def mean_manifest_field(path: Path, field: str) -> float:
    with path.open(newline="", encoding="utf-8") as handle:
        values = [
            float(row[field])
            for row in csv.DictReader(handle)
            if row.get("status") == "ok" and row.get(field)
        ]
    return float(np.mean(values)) if values else 0.0


def metric_mean(summary: dict, key: str) -> float:
    return float(summary[key]["mean"])


def main() -> int:
    dataset = require_motionstab()
    root = REPO_ROOT / "results" / "hybrid_pareto" / implementation_sha256()[:12]
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "motionstab.csv"
    if not manifest.is_file():
        run_module(
            "jetson_stabilizer.benchmarking.paper.build_manifest",
            str(dataset.root),
            "--output",
            str(manifest),
        )

    variants: list[tuple[str, list[str]]] = [("classic", ["hybrid.enabled=false"])]
    variants.extend(
        (
            f"hybrid-xfeat{top_k}",
            ["hybrid.enabled=true", f"hybrid.top_k={top_k}"],
        )
        for top_k in XFEAT_BUDGETS
    )
    workers = max(1, int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1))))
    rows: list[dict[str, object]] = []
    for label, overrides in variants:
        print(f"\n=== {label} ===", flush=True)
        rendered = root / label
        render_arguments = [
            str(manifest),
            "--method",
            "jetsonstab",
            "--config",
            str(CONFIG),
            "--output-dir",
            str(rendered),
            "--category",
            "QuickRotation",
            "--overwrite",
            "--fail-fast",
        ]
        for override in overrides:
            render_arguments.extend(("--set", override))
        run_module(
            "jetson_stabilizer.benchmarking.paper.render_manifest",
            *render_arguments,
        )
        metrics = rendered / "metrics"
        run_module(
            "jetson_stabilizer.benchmarking.paper.paper_metrics",
            str(rendered / "manifest.csv"),
            "--output-dir",
            str(metrics),
            "--method",
            label,
            "--workers",
            str(workers),
            "--fail-fast",
        )
        summary = json.loads((metrics / "summary.json").read_text(encoding="utf-8"))
        top_k = 0 if label == "classic" else int(label.rsplit("xfeat", 1)[1])
        rows.append(
            {
                "method": label,
                "xfeat_top_k": top_k,
                "encoded_processing_fps_mean": mean_processing_fps(
                    rendered / "manifest.csv"
                ),
                "learned_activation_fraction": mean_manifest_field(
                    rendered / "manifest.csv",
                    "learned_activation_fraction",
                ),
                "learned_use_fraction": mean_manifest_field(
                    rendered / "manifest.csv",
                    "learned_use_fraction",
                ),
                "stability_score": metric_mean(summary, "stability_score"),
                "hf_reduction_percent": metric_mean(
                    summary,
                    "independent_hf_reduction_percent",
                ),
                "fov_ratio": metric_mean(summary, "fov_ratio_mean"),
                "distortion_score": metric_mean(summary, "distortion_score_min"),
                "tile_correlation": metric_mean(summary, "tile_correlation_mean"),
                "registration_fraction": metric_mean(
                    summary,
                    "temporal_registration_fraction_output",
                ),
            }
        )
        output = root / "pareto.csv"
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(rows[-1], indent=2), flush=True)

    print(f"\nHybrid Pareto table: {root / 'pareto.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Score existing renders with paper-style C/D/S and write matched CSV tables."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent
METRICS = {
    "C_fov_proxy": "fov_ratio_mean",
    "D_distortion": "distortion_score_min",
    "S_paper_style": "paper_style_stability_score",
    "HF_reduction_percent": "independent_hf_reduction_percent",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else ROOT / candidate


def finite(row: dict, key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def identity_manifest(source: Path, destination: Path) -> Path:
    rows = read_csv(source)
    identity = []
    for row in rows:
        identity.append({
            "id": row["id"], "split": row["split"], "category": row["category"],
            "input": row["input"], "output": row["input"],
            "reference": row.get("reference", ""), "method": "identity",
        })
    write_csv(destination, identity, list(identity[0]))
    return destination


def score(manifest: Path, output: Path, method: str, workers: int,
          estimate_width: int, spatial_stride: int) -> Path:
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing manifest for {method}: {manifest}")
    command = [
        sys.executable, "-m", "jetson_stabilizer.benchmarking.paper.paper_metrics",
        str(manifest), "--output-dir", str(output), "--method", method,
        "--workers", str(workers), "--estimate-width", str(estimate_width),
        "--spatial-stride", str(spatial_stride), "--skip-reference", "--resume",
    ]
    print(f"Scoring {method}: {manifest}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    return output / "per_video.csv"


def compare(dataset: str, paths: dict[str, Path], output: Path) -> None:
    methods = {method: {row["id"]: row for row in read_csv(path)
                        if row.get("status") == "ok"}
               for method, path in paths.items()}
    common = set.intersection(*(set(rows) for rows in methods.values()))
    if not common:
        raise ValueError(f"No matched successful videos in {dataset}")
    source = next(iter(methods.values()))
    for key in common:
        inputs = {str(resolve(rows[key]["input"]).resolve()) for rows in methods.values()}
        if len(inputs) != 1:
            raise ValueError(f"Input mismatch for matched video {key}: {sorted(inputs)}")
    identity = methods.get("identity")
    rng = np.random.default_rng(2026)
    table = []
    paired = []
    categories = ["ALL", *sorted({source[key]["category"] for key in common})]
    for category in categories:
        ids = sorted(key for key in common
                     if category == "ALL" or source[key]["category"] == category)
        for method, rows in methods.items():
            record = {"dataset": dataset, "category": category,
                      "method": method, "videos": len(ids)}
            for label, field in METRICS.items():
                values = [value for key in ids
                          if (value := finite(rows[key], field)) is not None]
                record[label] = float(np.mean(values)) if len(values) == len(ids) else ""
                if len(values) == len(ids):
                    draws = rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1)
                    record[label + "_ci95_low"] = float(np.percentile(draws, 2.5))
                    record[label + "_ci95_high"] = float(np.percentile(draws, 97.5))
                else:
                    record[label + "_ci95_low"] = ""
                    record[label + "_ci95_high"] = ""
            coverage = [finite(rows[key], "spatial_registration_fraction") for key in ids]
            record["spatial_registration_fraction"] = (
                float(np.mean(coverage)) if all(v is not None for v in coverage) else ""
            )
            table.append(record)
            if identity is not None and method != "identity":
                for label, field in METRICS.items():
                    differences = [finite(rows[key], field) - finite(identity[key], field)
                                   for key in ids if finite(rows[key], field) is not None
                                   and finite(identity[key], field) is not None]
                    if len(differences) == len(ids):
                        draws = rng.choice(differences, size=(2000, len(ids)), replace=True).mean(axis=1)
                        paired.append({"dataset": dataset, "category": category,
                                       "method": method, "metric": label,
                                       "videos": len(ids),
                                       "mean_delta_vs_identity": float(np.mean(differences)),
                                       "ci95_low": float(np.percentile(draws, 2.5)),
                                       "ci95_high": float(np.percentile(draws, 97.5))})
    write_csv(output / "table.csv", table, list(table[0]))
    if paired:
        write_csv(output / "paired_vs_identity.csv", paired, list(paired[0]))
    (output / "protocol.json").write_text(json.dumps({
        "dataset": dataset, "methods": list(methods), "matched_videos": len(common),
        "metrics": {
            "C_fov_proxy": "Mean inverse affine scale from ORB input-output homography; not exact paper corner projection.",
            "D_distortion": "Minimum over frames of affine singular-value ratio.",
            "S_paper_style": "Minimum of translation-norm and rotation low-frequency squared FFT energy ratios, first five non-DC bins.",
            "HF_reduction_percent": "Repository diagnostic, not a paper Table 2 metric.",
        },
        "warning": "Compare methods scored on the same videos. Do not compare numeric values directly with published Table 2.",
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{dataset}: {len(common)} matched videos; table: {output / 'table.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="lightstab_comparison.yaml")
    args = parser.parse_args()
    settings = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    destination = resolve(settings.get("output_dir", "results/lightstab-comparison"))
    for dataset, group in settings["datasets"].items():
        if not group.get("enabled", True):
            continue
        output = destination / dataset
        paths = {}
        for method, value in group["methods"].items():
            if value == "identity":
                base = resolve(group["methods"]["jetsonstab"])
                manifest = identity_manifest(base, output / "identity_manifest.csv")
            else:
                manifest = resolve(value)
            paths[method] = score(
                manifest, output / method, method,
                int(settings.get("workers", 2)),
                int(settings.get("estimate_width", 640)),
                int(settings.get("spatial_stride", 1)),
            )
        compare(dataset, paths, output)


if __name__ == "__main__":
    main()

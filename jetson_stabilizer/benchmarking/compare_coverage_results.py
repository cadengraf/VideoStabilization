#!/usr/bin/env python3
"""Paired video-level statistics for geometric source-coverage evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from jetson_stabilizer.benchmarking.compare_paper_results import (
    bootstrap_mean_ci,
    holm_adjust,
    paired_randomization_p,
)


METRICS = [
    "valid_output_ratio_mean",
    "valid_output_ratio_min",
    "valid_output_ratio_p05",
    "retained_source_ratio_mean",
    "retained_source_ratio_min",
    "retained_source_ratio_p05",
]


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return {
            row["id"]: row for row in csv.DictReader(handle) if row["status"] == "ok"
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="LABEL=per_video.csv")
    parser.add_argument("--method", required=True, help="LABEL=per_video.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    baseline_name, baseline_path = args.baseline.split("=", 1)
    method_name, method_path = args.method.split("=", 1)
    baseline = load(baseline_path); method = load(method_path)
    common = sorted(set(baseline) & set(method))
    rng = np.random.default_rng(args.seed)
    records = []
    for metric in METRICS:
        first = np.asarray([float(baseline[key][metric]) for key in common])
        second = np.asarray([float(method[key][metric]) for key in common])
        differences = second - first
        low, high = bootstrap_mean_ci(differences, rng, args.bootstrap_samples)
        deviation = float(np.std(differences, ddof=1))
        records.append({
            "baseline": baseline_name, "method": method_name, "metric": metric,
            "n": len(common), "mean_improvement": float(np.mean(differences)),
            "ci95_low": float(low), "ci95_high": float(high),
            "paired_cohens_dz": float(np.mean(differences) / deviation) if deviation else float("nan"),
            "p_value": paired_randomization_p(differences, rng, args.permutation_samples),
            "p_holm": float("nan"),
        })
    holm_adjust(records)
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "paired_tests.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    (output_dir / "metadata.json").write_text(json.dumps({
        "baseline": args.baseline, "method": args.method, "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "permutation_samples": args.permutation_samples,
        "statistical_unit": "video", "correction": "Holm",
    }, indent=2) + "\n")
    for record in records:
        print(
            f"{record['metric']}: {record['mean_improvement']:+.6f} "
            f"[{record['ci95_low']:+.6f}, {record['ci95_high']:+.6f}], "
            f"p_holm={record['p_holm']:.6g}"
        )


if __name__ == "__main__":
    main()

"""Score saved QuickRotation renders without rendering or changing the videos.

Run ``python audit_metric_disagreement.py`` to compare the existing 1.08x
baseline and 1.04x variants on clips 27 and 28. The CSV preserves every
component; it does not invent a combined quality score.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

from jetson_stabilizer.benchmarking.paper.paper_metrics import (
    EvaluatorConfig,
    evaluate_triplet,
)
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


FIELDS = (
    "id", "variant", "frames", "independent_hf_reduction_percent",
    "fov_normalized_hf_reduction_percent", "input_hf_rms", "output_hf_rms",
    "fov_normalized_output_hf_rms", "input_motion_shock_p95_px",
    "output_motion_shock_p95_px", "fov_normalized_output_motion_shock_p95_px",
    "motion_shock_reduction_percent", "fov_normalized_motion_shock_reduction_percent",
    "stability_score", "paper_style_stability_score",
    "fov_ratio_mean", "retained_source_area_mean", "valid_output_coverage_mean",
    "temporal_registration_fraction_output", "spatial_registration_fraction",
)


def manifest_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def main() -> int:
    use_project_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", default=["27", "28"])
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "results" / "metric-audit" / "quickrotation_zoom.csv",
    )
    args = parser.parse_args()
    root = REPO_ROOT / "results" / "overnight" / "quickrotation-jetson"
    manifests = {
        "baseline_108": manifest_rows(root / "baseline" / "manifest.csv"),
        "zoom_104": manifest_rows(root / "variants" / "zoom_104" / "manifest.csv"),
    }
    cv2.setNumThreads(1)
    records = []
    config = EvaluatorConfig()
    for clip in args.clips:
        identifier = f"QuickRotation/{clip}"
        baseline = manifests["baseline_108"].get(identifier)
        candidate = manifests["zoom_104"].get(identifier)
        if baseline is None or candidate is None:
            raise ValueError(f"Missing saved render for {identifier}")
        if baseline["input"] != candidate["input"]:
            raise ValueError(f"Different input videos for {identifier}")
        for variant, entry in (("baseline_108", baseline), ("zoom_104", candidate)):
            if entry.get("status") != "ok":
                raise ValueError(f"Saved render failed: {identifier}/{variant}")
            print(f"Scoring {identifier}/{variant}", flush=True)
            result = evaluate_triplet(
                Path(entry["input"]), Path(entry["output"]), None, config,
            )
            records.append({"id": identifier, "variant": variant, **result})

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in FIELDS} for row in records)
    print(f"Metric audit: {output}")
    for row in records:
        print(
            f"{row['id']} {row['variant']}: "
            f"HF {row['independent_hf_reduction_percent']:.2f}%, "
            f"source-scale HF {row['fov_normalized_hf_reduction_percent']:.2f}%, "
            f"source-scale shock p95 "
            f"{row['fov_normalized_output_motion_shock_p95_px']:.2f} px, "
            f"LF {row['stability_score']:.3f}, "
            f"FOV {row['fov_ratio_mean']:.3f}"
        )
    by_clip = {(row["id"], row["variant"]): row for row in records}
    for clip in args.clips:
        identifier = f"QuickRotation/{clip}"
        baseline = by_clip[(identifier, "baseline_108")]
        candidate = by_clip[(identifier, "zoom_104")]
        preferences = []
        for label, field, higher_better in (
            ("original HF", "independent_hf_reduction_percent", True),
            ("source-scale HF", "fov_normalized_hf_reduction_percent", True),
            ("source-scale shock", "fov_normalized_output_motion_shock_p95_px", False),
            ("LF stability", "stability_score", True),
        ):
            before, after = baseline[field], candidate[field]
            winner = (
                "tie" if abs(before - after) < 1e-9
                else "baseline" if (before > after) == higher_better
                else "zoom 1.04"
            )
            preferences.append(f"{label}: {winner}")
        print(f"{identifier} metric rankings: {'; '.join(preferences)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the frozen candidate on all MotionStab videos and report by category."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from jetson_stabilizer.benchmarking.paper.study import (
    CANDIDATE_CONFIG,
    ROOT as STUDY_ROOT,
    implementation_sha256,
    protocol_sha256,
    require_frozen_development,
    sha256,
)
from jetson_stabilizer.datasets import EXPECTED_PAIR_COUNT, require_motionstab
from jetson_stabilizer.workflows import REPO_ROOT


SUBMISSION_ROOT = REPO_ROOT / "results" / "submission"
METRICS = (
    ("stability_score", "LF ratio"),
    ("independent_hf_reduction_percent", "HF reduction"),
    ("fov_ratio_mean", "FOV"),
    ("distortion_score_min", "Distortion"),
    ("tile_correlation_mean", "Correlation"),
)


def run_module(name: str, *arguments: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", name, *map(str, arguments)],
        cwd=REPO_ROOT,
        check=False,
    )
    if completed.returncode:
        raise SystemExit(completed.returncode)


def validate_heldout(frozen: dict) -> dict:
    path = STUDY_ROOT / "heldout" / "decision.json"
    if not path.is_file():
        raise SystemExit("Held-out decision is missing. Run 'make evaluate' first.")
    decision = json.loads(path.read_text(encoding="utf-8"))
    if not decision.get("passed"):
        raise SystemExit("Held-out DeepStab gate did not pass.")
    for key in ("candidate_config_sha256", "implementation_sha256", "protocol_sha256"):
        if decision.get(key) != frozen.get(key):
            raise SystemExit(f"Held-out decision has a stale {key}.")
    return decision


def successful_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("status") == "ok"]


def aggregate_rows(path: Path, method: str) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            (row["category"], row["metric"]): row
            for row in csv.DictReader(handle)
            if row["method"] == method
        }


def write_category_tables(comparison: Path) -> dict[str, dict[str, float]]:
    records = aggregate_rows(comparison / "aggregate.csv", "risk")
    categories = sorted({category for category, _ in records if category != "ALL"})
    ordered = ["ALL", *categories]
    markdown = [
        "| Category | Videos | LF ratio ↑ | HF reduction ↑ | FOV ↑ | Distortion ↑ | Correlation ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    latex = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Category & $N$ & LF ratio & HF red. & FOV & Dist. & Corr. \\",
        r"\midrule",
    ]
    report: dict[str, dict[str, float]] = {}
    for category in ordered:
        values = [records[(category, key)] for key, _ in METRICS]
        count = int(values[0]["n"])
        means = [float(value["mean"]) for value in values]
        report[category] = {
            "videos": count,
            **{key: mean for (key, _), mean in zip(METRICS, means)},
        }
        label = "Overall" if category == "ALL" else category
        markdown.append(
            f"| {label} | {count} | {means[0]:.3f} | {means[1]:.3f} | "
            f"{means[2]:.3f} | {means[3]:.3f} | {means[4]:.3f} |"
        )
        latex_label = label.replace("_", r"\_")
        latex.append(
            f"{latex_label} & {count} & {means[0]:.3f} & {means[1]:.3f} & "
            f"{means[2]:.3f} & {means[3]:.3f} & {means[4]:.3f} \\\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (comparison / "category_table.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    (comparison / "category_table.tex").write_text(
        "\n".join(latex) + "\n", encoding="utf-8"
    )
    print("\n".join(markdown), flush=True)
    return report


def main() -> int:
    frozen = require_frozen_development()
    heldout = validate_heldout(frozen)
    if implementation_sha256() != frozen["implementation_sha256"]:
        raise SystemExit("Frozen implementation changed.")
    if protocol_sha256() != frozen["protocol_sha256"]:
        raise SystemExit("Frozen protocol changed.")
    if sha256(CANDIDATE_CONFIG) != frozen["candidate_config_sha256"]:
        raise SystemExit("Frozen candidate config changed.")

    dataset = require_motionstab()
    if len(dataset.unstable_videos) != EXPECTED_PAIR_COUNT:
        raise SystemExit(
            f"Expected {EXPECTED_PAIR_COUNT} MotionStab pairs, found "
            f"{len(dataset.unstable_videos)}."
        )
    root = SUBMISSION_ROOT / frozen["implementation_sha256"][:12]
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "motionstab.csv"
    run_module(
        "jetson_stabilizer.benchmarking.paper.build_manifest",
        str(dataset.root),
        "--output",
        str(manifest),
    )

    rendered: dict[str, Path] = {}
    for method in ("identity", "reference"):
        output = root / "motionstab" / method
        run_module(
            "jetson_stabilizer.benchmarking.paper.render_manifest",
            str(manifest),
            "--method",
            method,
            "--output-dir",
            str(output),
            "--fail-fast",
        )
        rendered[method] = output

    risk = root / "motionstab" / "risk"
    run_module(
        "jetson_stabilizer.benchmarking.paper.render_manifest",
        str(manifest),
        "--method",
        "jetsonstab",
        "--config",
        str(CANDIDATE_CONFIG),
        "--output-dir",
        str(risk),
        "--fail-fast",
    )
    rendered["risk"] = risk

    workers = max(1, int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1))))
    metrics: dict[str, Path] = {}
    for method, directory in rendered.items():
        output = directory / "metrics"
        run_module(
            "jetson_stabilizer.benchmarking.paper.paper_metrics",
            str(directory / "manifest.csv"),
            "--output-dir",
            str(output),
            "--method",
            method,
            "--workers",
            str(workers),
            "--fail-fast",
        )
        metrics[method] = output / "per_video.csv"

    nndvs_manifest = (
        REPO_ROOT
        / "results"
        / "external_nndvs_full_20260814"
        / "imported"
        / "manifest.csv"
    )
    if not nndvs_manifest.is_file():
        raise SystemExit(
            "The official 220-video NNDVS manifest is missing. Restore the "
            "completed external baseline before final submission reporting."
        )
    nndvs_output = root / "motionstab" / "nndvs" / "metrics"
    run_module(
        "jetson_stabilizer.benchmarking.paper.paper_metrics",
        str(nndvs_manifest),
        "--output-dir",
        str(nndvs_output),
        "--method",
        "nndvs",
        "--workers",
        str(workers),
        "--fail-fast",
    )
    nndvs = nndvs_output / "per_video.csv"
    if len(successful_rows(nndvs)) != EXPECTED_PAIR_COUNT:
        raise SystemExit("Official NNDVS baseline did not complete all 220 videos.")
    metrics["nndvs"] = nndvs

    comparison = root / "motionstab" / "comparison"
    arguments: list[str] = []
    for method, path in metrics.items():
        arguments.extend(("--result", f"{method}={path}"))
    run_module(
        "jetson_stabilizer.benchmarking.paper.compare_paper_results",
        *arguments,
        "--baseline",
        "identity",
        "--output-dir",
        str(comparison),
    )

    rows = successful_rows(metrics["risk"])
    counts = Counter(row["category"] for row in rows)
    category_metrics = write_category_tables(comparison)
    negative = Counter(
        row["category"]
        for row in rows
        if float(row["independent_hf_reduction_percent"]) < 0.0
    )
    passed = (
        len(rows) == EXPECTED_PAIR_COUNT
        and set(counts) == set(dataset.categories)
        and sum(counts.values()) == EXPECTED_PAIR_COUNT
    )
    decision = {
        "stage": "submission_quality",
        "passed": passed,
        "candidate_config_sha256": frozen["candidate_config_sha256"],
        "implementation_sha256": frozen["implementation_sha256"],
        "protocol_sha256": frozen["protocol_sha256"],
        "heldout_decision_sha256": hashlib.sha256(
            (STUDY_ROOT / "heldout" / "decision.json").read_bytes()
        ).hexdigest(),
        "heldout_passed": heldout["passed"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "videos": len(rows),
        "category_counts": dict(sorted(counts.items())),
        "negative_hf_reduction_videos": dict(sorted(negative.items())),
        "category_metrics": category_metrics,
        "external_nndvs_included": True,
        "artifacts": str(root.relative_to(REPO_ROOT)),
    }
    (root / "decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    (SUBMISSION_ROOT / "decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    if not passed:
        raise SystemExit("Submission quality gate failed; see decision.json.")
    print(f"Submission quality gate PASSED: {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

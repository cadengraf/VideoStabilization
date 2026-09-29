"""Leakage-safe development, held-out evaluation, and deployment gates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from jetson_stabilizer.datasets import DATASET_DIRECTORY, require_deepstab, require_motionstab
from jetson_stabilizer.workflows import REPO_ROOT


ROOT = REPO_ROOT / "results" / "study"
BASELINE_CONFIG = REPO_ROOT / "configs" / "jetson_nano.yaml"
CANDIDATE_CONFIG = REPO_ROOT / "configs" / "development_bounded_coherence.yaml"
LEGACY_INTENT_OVERRIDE = "smoothing.intent_coherence_enabled=false"
COHERENT_INTENT_OVERRIDE = "smoothing.intent_coherence_enabled=true"
STRESSES = ("none", "blur", "parallax", "rolling-shutter", "feature-loss", "crop-saturation", "combined")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("develop", "heldout", "jetson"), default="develop")
    return parser.parse_args()


def run(*arguments: str) -> None:
    command = [sys.executable, *map(str, arguments)]
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def module(name: str, *arguments: str) -> None:
    run("-m", name, *arguments)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        CANDIDATE_CONFIG,
        REPO_ROOT / "jetson_stabilizer" / "config.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "transform_geometry.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "feature_motion.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "hybrid_features.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "causal_path.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "crop_constraint.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "risk_control.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "frame_engine.py",
        REPO_ROOT / "jetson_stabilizer" / "causal_global_stabilization" / "pipeline.py",
        REPO_ROOT
        / "jetson_stabilizer"
        / "benchmarking"
        / "paper"
        / "hybrid_pareto.py",
    ):
        digest.update(str(path.relative_to(REPO_ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def protocol_sha256() -> str:
    digest = hashlib.sha256()
    for path in (
        REPO_ROOT / "jetson_stabilizer" / "datasets.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "build_manifest.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "benchmark_synthetic.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "render_manifest.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "paper_metrics.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "compare_paper_results.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "prepare_deepstab.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "run_vidstab_baseline.py",
        REPO_ROOT / "jetson_stabilizer" / "benchmarking" / "paper" / "study.py",
    ):
        digest.update(str(path.relative_to(REPO_ROOT)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def successful_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("status") == "ok"]


def mean(rows: list[dict[str, str]], key: str) -> float:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return float(np.mean(values))


def motionstab_manifest(root: Path) -> Path:
    dataset = require_motionstab()
    manifest = root / "motionstab.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    module(
        "jetson_stabilizer.benchmarking.paper.build_manifest",
        str(dataset.root), "--output", str(manifest),
    )
    return manifest


def evaluate(rendered: Path, method: str, workers: int) -> Path:
    metrics = rendered / "metrics"
    module(
        "jetson_stabilizer.benchmarking.paper.paper_metrics",
        str(rendered / "manifest.csv"), "--output-dir", str(metrics),
        "--method", method, "--workers", str(workers), "--fail-fast",
    )
    return metrics / "per_video.csv"


def render(
    manifest: Path,
    output: Path,
    config: Path,
    category: str = "",
    overrides: tuple[str, ...] = (),
) -> None:
    arguments = (
        str(manifest), "--method", "jetsonstab", "--config", str(config),
        "--output-dir", str(output), "--fail-fast",
    )
    if category:
        arguments += ("--category", category)
    for override in overrides:
        arguments += ("--set", override)
    module("jetson_stabilizer.benchmarking.paper.render_manifest", *arguments)


def write_decision(path: Path, decision: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2), flush=True)


def develop() -> bool:
    """Use only deterministic synthetic data and MotionStab."""
    decision_root = ROOT / "development"
    previous_decision = decision_root / "decision.json"
    if previous_decision.is_file():
        previous = json.loads(previous_decision.read_text(encoding="utf-8"))
        archive = (
            decision_root / "runs"
            / f"{previous['implementation_sha256'][:12]}-{previous['protocol_sha256'][:12]}"
            / "decision.json"
        )
        if not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(previous_decision.read_bytes())
    implementation_hash = implementation_sha256()
    protocol_hash = protocol_sha256()
    root = decision_root / "runs" / f"{implementation_hash[:12]}-{protocol_hash[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    variants = (
        ("legacy", (LEGACY_INTENT_OVERRIDE,)),
        ("coherent", (COHERENT_INTENT_OVERRIDE,)),
    )
    synthetic: dict[str, dict[str, dict]] = {name: {} for name, _ in variants}
    for config_name, overrides in variants:
        for stress in STRESSES:
            output = root / "synthetic" / f"{config_name}-{stress}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            module(
                "jetson_stabilizer.benchmarking.benchmark_synthetic",
                "--config", str(CANDIDATE_CONFIG), "--frames", "240",
                "--motion-profile", "quick-rotation", "--stress-profile", stress,
                "--output-json", str(output),
                *(value for override in overrides for value in ("--set", override)),
            )
            synthetic[config_name][stress] = json.loads(
                output.read_text(encoding="utf-8")
            )

    manifest = motionstab_manifest(root)
    baseline_dir = root / "motionstab" / "legacy"
    candidate_dir = root / "motionstab" / "coherent"
    render(
        manifest, baseline_dir, CANDIDATE_CONFIG, "QuickRotation",
        (LEGACY_INTENT_OVERRIDE,),
    )
    render(
        manifest, candidate_dir, CANDIDATE_CONFIG, "QuickRotation",
        (COHERENT_INTENT_OVERRIDE,),
    )
    workers = max(1, int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1))))
    baseline_csv = evaluate(baseline_dir, "legacy", workers)
    candidate_csv = evaluate(candidate_dir, "coherent", workers)
    comparison = root / "comparison"
    module(
        "jetson_stabilizer.benchmarking.paper.compare_paper_results",
        "--result", f"legacy={baseline_csv}",
        "--result", f"coherent={candidate_csv}",
        "--baseline", "legacy", "--output-dir", str(comparison),
    )
    baseline = successful_rows(baseline_csv)
    candidate = successful_rows(candidate_csv)
    values = {
        "stability_delta": mean(candidate, "stability_score") - mean(baseline, "stability_score"),
        "hf_reduction_delta_points": mean(candidate, "independent_hf_reduction_percent") - mean(baseline, "independent_hf_reduction_percent"),
        "fov_delta": mean(candidate, "fov_ratio_mean") - mean(baseline, "fov_ratio_mean"),
        "distortion_delta": mean(candidate, "distortion_score_min") - mean(baseline, "distortion_score_min"),
        "correlation_delta": mean(candidate, "tile_correlation_mean") - mean(baseline, "tile_correlation_mean"),
        "synthetic_shake_delta_min": min(
            synthetic["coherent"][stress]["shake_reduction_percent"]
            - synthetic["legacy"][stress]["shake_reduction_percent"]
            for stress in STRESSES
        ),
        "synthetic_valid_ratio_delta_min": min(
            synthetic["coherent"][stress]["minimum_valid_pixel_ratio"]
            - synthetic["legacy"][stress]["minimum_valid_pixel_ratio"]
            for stress in STRESSES
        ),
    }
    gates = {
        "all_44_videos": len(baseline) == 44 and len(candidate) == 44,
        "stability_noninferior": values["stability_delta"] >= -0.002,
        "hf_gain": values["hf_reduction_delta_points"] >= 1.0,
        "fov_safe": values["fov_delta"] >= -0.002,
        "distortion_safe": values["distortion_delta"] >= -0.002,
        "correlation_safe": values["correlation_delta"] >= -0.001,
        "synthetic_shake_noninferior": values["synthetic_shake_delta_min"] >= -0.1,
        "synthetic_coverage_safe": values["synthetic_valid_ratio_delta_min"] >= -1e-6,
    }
    passed = all(gates.values())
    write_decision(
        decision_root / "decision.json",
        {
            "stage": "development",
            "controller": "bounded_coherence",
            "passed": passed,
            "development_data": ["synthetic", "MotionStab/QuickRotation"],
            "excluded_data": ["NUS", "DeepStab"],
            "ablation": {
                "shared_config": str(CANDIDATE_CONFIG.relative_to(REPO_ROOT)),
                "legacy_override": LEGACY_INTENT_OVERRIDE,
                "candidate_override": COHERENT_INTENT_OVERRIDE,
                "only_changed_variable": "smoothing.intent_coherence_enabled",
            },
            "candidate_config_sha256": sha256(CANDIDATE_CONFIG),
            "implementation_sha256": implementation_hash,
            "protocol_sha256": protocol_hash,
            "artifacts": str(root.relative_to(REPO_ROOT)),
            "metrics": values,
            "gates": gates,
            "next": "heldout" if passed else "redesign_on_development_data",
        },
    )
    return passed


def require_frozen_development() -> dict:
    decision_path = ROOT / "development" / "decision.json"
    if not decision_path.is_file():
        raise SystemExit("No development decision. Run 'make develop' first.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision.get("passed"):
        raise SystemExit("Development quality gate failed; held-out evaluation is locked.")
    if decision.get("candidate_config_sha256") != sha256(CANDIDATE_CONFIG):
        raise SystemExit("Candidate config changed after development; run 'make develop' again.")
    if decision.get("implementation_sha256") != implementation_sha256():
        raise SystemExit("Candidate implementation changed; run 'make develop' again.")
    if decision.get("protocol_sha256") != protocol_sha256():
        raise SystemExit("Evaluation protocol changed; run 'make develop' again.")
    return decision


def heldout() -> bool:
    """Evaluate the frozen candidate once on untouched DeepStab and libvidstab."""
    frozen = require_frozen_development()
    dataset = require_deepstab()
    manifest = DATASET_DIRECTORY / "DeepStab" / "manifest.csv"
    if not manifest.is_file():
        module("jetson_stabilizer.benchmarking.paper.prepare_deepstab")
    root = ROOT / "heldout" / "runs" / frozen["implementation_sha256"][:12]
    candidate_dir = root / "risk"
    identity_dir = root / "identity"
    reference_dir = root / "reference"
    external_dir = root / "libvidstab"
    render(manifest, candidate_dir, CANDIDATE_CONFIG)
    module(
        "jetson_stabilizer.benchmarking.paper.render_manifest", str(manifest),
        "--method", "identity", "--output-dir", str(identity_dir), "--fail-fast",
    )
    module(
        "jetson_stabilizer.benchmarking.paper.render_manifest", str(manifest),
        "--method", "reference", "--output-dir", str(reference_dir), "--fail-fast",
    )
    module(
        "jetson_stabilizer.benchmarking.paper.run_vidstab_baseline", str(manifest),
        "--output-dir", str(external_dir),
    )
    workers = max(1, int(os.environ.get("WORKERS", min(8, os.cpu_count() or 1))))
    csvs = {
        "identity": evaluate(identity_dir, "identity", workers),
        "risk": evaluate(candidate_dir, "risk", workers),
        "libvidstab": evaluate(external_dir, "libvidstab", workers),
        "reference": evaluate(reference_dir, "reference", workers),
    }
    comparison = root / "comparison"
    arguments: list[str] = []
    for method, path in csvs.items():
        arguments.extend(("--result", f"{method}={path}"))
    module(
        "jetson_stabilizer.benchmarking.paper.compare_paper_results",
        *arguments, "--baseline", "identity", "--output-dir", str(comparison),
    )
    identity = successful_rows(csvs["identity"])
    risk = successful_rows(csvs["risk"])
    values = {
        "stability_delta_vs_input": mean(risk, "stability_score") - mean(identity, "stability_score"),
        "hf_reduction_percent": mean(risk, "independent_hf_reduction_percent"),
        "fov": mean(risk, "fov_ratio_mean"),
        "distortion": mean(risk, "distortion_score_min"),
        "correlation": mean(risk, "tile_correlation_mean"),
    }
    gates = {
        "all_pairs": len(identity) == len(risk) == len(dataset.pairs),
        "stability_improves": values["stability_delta_vs_input"] > 0.0,
        "hf_improves": values["hf_reduction_percent"] > 0.0,
        "fov": values["fov"] >= 0.90,
        "distortion": values["distortion"] >= 0.93,
        "correlation": values["correlation"] >= 0.95,
    }
    passed = all(gates.values())
    write_decision(
        ROOT / "heldout" / "decision.json",
        {
            "stage": "heldout",
            "passed": passed,
            "dataset": "DeepStab",
            "candidate_config_sha256": frozen["candidate_config_sha256"],
            "implementation_sha256": frozen["implementation_sha256"],
            "protocol_sha256": frozen["protocol_sha256"],
            "artifacts": str(root.relative_to(REPO_ROOT)),
            "metrics": values,
            "gates": gates,
            "next": "jetson" if passed else "report_without_retuning_on_DeepStab",
        },
    )
    return passed


def jetson() -> bool:
    frozen = require_frozen_development()
    decision_path = ROOT / "heldout" / "decision.json"
    if not decision_path.is_file():
        raise SystemExit("Held-out quality gate has not passed; Jetson benchmark is locked.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if (
        not decision.get("passed")
        or decision.get("implementation_sha256") != frozen["implementation_sha256"]
        or decision.get("protocol_sha256") != frozen["protocol_sha256"]
    ):
        raise SystemExit("Held-out result is missing, failed, or stale; Jetson is locked.")
    completed = subprocess.run([sys.executable, "-m", "jetson_stabilizer.benchmarking.jetson.system_benchmark"], cwd=REPO_ROOT)
    return completed.returncode == 0


def main() -> int:
    stage = parse_args().stage
    passed = {"develop": develop, "heldout": heldout, "jetson": jetson}[stage]()
    if not passed:
        print(f"{stage.capitalize()} gate FAILED; later stages were not run.")
        return 2
    print(f"{stage.capitalize()} gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

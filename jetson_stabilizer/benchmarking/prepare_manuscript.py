"""Validate final artifacts and stage generated assets for the manuscript."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from jetson_stabilizer.benchmarking.study import (
    BASELINE_CONFIG,
    CANDIDATE_CONFIG,
    ROOT as STUDY_ROOT,
    require_frozen_development,
    sha256,
)
from jetson_stabilizer.benchmarking.submission_quality import SUBMISSION_ROOT
from jetson_stabilizer.workflows import REPO_ROOT


GENERATED = REPO_ROOT / "docs" / "paper" / "generated"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_result(environment_name: str, prefix: str, required: str) -> Path:
    override = os.environ.get(environment_name)
    if override:
        candidates = [Path(override).expanduser().resolve()]
    else:
        candidates = sorted(
            (
                path
                for path in (REPO_ROOT / "results").glob(f"{prefix}_*")
                if path.is_dir()
                and not (
                    prefix == "system"
                    and path.name.startswith(
                        ("system_activation_", "system_risk_ablation_")
                    )
                )
            ),
            reverse=True,
        )
    for path in candidates:
        status = path / "status.txt"
        if (
            path.is_dir()
            and (path / required).is_file()
            and status.is_file()
            and "status=complete" in status.read_text(encoding="utf-8")
        ):
            return path
    hint = f" Set {environment_name}=/absolute/result/path." if override else ""
    raise SystemExit(f"No complete {prefix} result contains {required}.{hint}")


def verify_clocked_system(path: Path, hashes: tuple[str, ...]) -> None:
    system = (path / "system.txt").read_text(encoding="utf-8", errors="replace")
    missing = [digest for digest in hashes if digest not in system]
    if missing:
        raise SystemExit(f"{path} does not contain the frozen config hash(es): {missing}")
    proof = path / "jetson-clocks-show.txt"
    if not proof.is_file():
        raise SystemExit(f"{path} has no captured jetson-clocks-show.txt")
    proof_text = proof.read_text(encoding="utf-8", errors="replace")
    if "NV Power Mode: 25W" not in proof_text:
        raise SystemExit(f"{proof} does not record the required 25-W power mode")
    pairs = []
    for line in proof_text.splitlines():
        if line.startswith("cpu") or line.startswith("GPU "):
            match = re.search(r"MinFreq=(\d+) MaxFreq=(\d+)", line)
            if match:
                pairs.append((int(match.group(1)), int(match.group(2))))
    if len(pairs) < 2 or any(low != high for low, high in pairs):
        raise SystemExit(f"{proof} does not demonstrate fixed CPU/GPU clocks")


def aggregate(path: Path, method: str, category: str, metric: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (
                row["method"] == method
                and row["category"] == category
                and row["metric"] == metric
            ):
                return row
    raise KeyError((method, category, metric))


def paired(path: Path, method: str, metric: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] == method and row["metric"] == metric:
                return row
    raise KeyError((method, metric))


def system_row(rows: list[dict], suffix: str) -> dict:
    matches = [row for row in rows if str(row["profile"]).endswith(suffix)]
    if len(matches) != 1:
        raise SystemExit(f"Expected one systems row ending in {suffix}, found {len(matches)}")
    return matches[0]


def macro(name: str, value: object) -> str:
    return rf"\newcommand{{\{name}}}{{{value}}}"


def main() -> int:
    frozen = require_frozen_development()
    submission_decision = load_json(SUBMISSION_ROOT / "decision.json")
    if not submission_decision.get("passed"):
        raise SystemExit("Final MotionStab quality gate has not passed.")
    for key in ("candidate_config_sha256", "implementation_sha256", "protocol_sha256"):
        if submission_decision.get(key) != frozen.get(key):
            raise SystemExit(f"Final MotionStab decision has stale {key}.")
    quality = REPO_ROOT / submission_decision["artifacts"]
    qualitative = quality / "qualitative"
    for required in ("selection.csv", "table.tex", "overview.jpg"):
        if not (qualitative / required).is_file():
            raise SystemExit("Run 'make qualitative' before preparing the manuscript.")

    heldout_decision = load_json(STUDY_ROOT / "heldout" / "decision.json")
    if not heldout_decision.get("passed"):
        raise SystemExit("Held-out DeepStab result did not pass.")
    heldout = REPO_ROOT / heldout_decision["artifacts"]

    system = resolve_result("JETSON_RESULT", "system", "paper-summary.tex")
    if system.name.startswith(("system_activation_", "system_risk_ablation_")):
        raise SystemExit("JETSON_RESULT must be the complete multi-resolution risk run.")
    ablation = resolve_result(
        "JETSON_ABLATION_RESULT", "system_risk_ablation", "risk-comparison.tex"
    )
    verify_clocked_system(system, (frozen["candidate_config_sha256"],))
    verify_clocked_system(
        ablation,
        (sha256(BASELINE_CONFIG), frozen["candidate_config_sha256"]),
    )

    motion_comparison = quality / "motionstab" / "comparison"
    sources = {
        "motionstab_table.tex": motion_comparison / "table.tex",
        "motionstab_category_table.tex": motion_comparison / "category_table.tex",
        "motionstab_pareto.pdf": motion_comparison / "stability_fov_pareto.pdf",
        "deepstab_table.tex": heldout / "comparison" / "table.tex",
        "system_table.tex": system / "paper-summary.tex",
        "risk_overhead_table.tex": ablation / "risk-comparison.tex",
        "qualitative_table.tex": qualitative / "table.tex",
        "qualitative_overview.jpg": qualitative / "overview.jpg",
    }
    GENERATED.mkdir(parents=True, exist_ok=True)
    for destination, source in sources.items():
        if not source.is_file():
            raise SystemExit(f"Required final artifact is missing: {source}")
        shutil.copyfile(source, GENERATED / destination)

    motion_aggregate = motion_comparison / "aggregate.csv"
    motion_paired = motion_comparison / "paired_tests.csv"
    deep_aggregate = heldout / "comparison" / "aggregate.csv"
    deep_paired = heldout / "comparison" / "paired_tests.csv"
    motion_hf = aggregate(motion_aggregate, "risk", "ALL", "independent_hf_reduction_percent")
    motion_lf = aggregate(motion_aggregate, "risk", "ALL", "stability_score")
    motion_fov = aggregate(motion_aggregate, "risk", "ALL", "fov_ratio_mean")
    quick_hf = aggregate(motion_aggregate, "risk", "QuickRotation", "independent_hf_reduction_percent")
    motion_hf_pair = paired(motion_paired, "risk", "independent_hf_reduction_percent")
    nndvs_hf = aggregate(motion_aggregate, "nndvs", "ALL", "independent_hf_reduction_percent")
    deep_hf = aggregate(deep_aggregate, "risk", "ALL", "independent_hf_reduction_percent")
    deep_lf = aggregate(deep_aggregate, "risk", "ALL", "stability_score")
    deep_fov = aggregate(deep_aggregate, "risk", "ALL", "fov_ratio_mean")
    deep_dist = aggregate(deep_aggregate, "risk", "ALL", "distortion_score_min")
    deep_corr = aggregate(deep_aggregate, "risk", "ALL", "tile_correlation_mean")
    deep_lib_hf = aggregate(deep_aggregate, "libvidstab", "ALL", "independent_hf_reduction_percent")
    deep_lf_pair = paired(deep_paired, "risk", "stability_score")

    system_rows = load_json(system / "paper-summary.json")
    system_algorithm = system_row(system_rows, "-720p-algorithm")
    system_encoded = system_row(system_rows, "-720p-encoded")
    risk_rows = load_json(ablation / "risk-comparison.json")
    risk_algorithm = next(row for row in risk_rows if row["path"] == "algorithm")
    risk_encoded = next(row for row in risk_rows if row["path"] == "encoded")
    with (qualitative / "selection.csv").open(newline="", encoding="utf-8") as handle:
        qualitative_rows = list(csv.DictReader(handle))

    macros = [
        "% Generated from hash-validated final artifacts; do not edit.",
        macro("FrozenImplementation", frozen["implementation_sha256"][:12]),
        macro("FrozenProtocol", frozen["protocol_sha256"][:12]),
        macro("MotionVideos", submission_decision["videos"]),
        macro("MotionHF", f"{float(motion_hf['mean']):.1f}"),
        macro("MotionHFLow", f"{float(motion_hf['ci95_low']):.1f}"),
        macro("MotionHFHigh", f"{float(motion_hf['ci95_high']):.1f}"),
        macro("MotionLF", f"{float(motion_lf['mean']):.3f}"),
        macro("MotionFOV", f"{float(motion_fov['mean']):.3f}"),
        macro("MotionQuickHF", f"{float(quick_hf['mean']):.1f}"),
        macro("MotionHFEffect", f"{float(motion_hf_pair['mean_oriented_improvement']):.1f}"),
        macro("MotionNNDVSHF", f"{float(nndvs_hf['mean']):.1f}"),
        macro(
            "MotionNNDVSGap",
            f"{float(nndvs_hf['mean']) - float(motion_hf['mean']):.1f}",
        ),
        macro("DeepVideos", int(deep_hf["n"])),
        macro("DeepHF", f"{float(deep_hf['mean']):.1f}"),
        macro("DeepHFLow", f"{float(deep_hf['ci95_low']):.1f}"),
        macro("DeepHFHigh", f"{float(deep_hf['ci95_high']):.1f}"),
        macro("DeepLF", f"{float(deep_lf['mean']):.3f}"),
        macro("DeepLFGain", f"{float(deep_lf_pair['mean_oriented_improvement']):.4f}"),
        macro("DeepFOV", f"{float(deep_fov['mean']):.3f}"),
        macro("DeepDistortion", f"{float(deep_dist['mean']):.3f}"),
        macro("DeepCorrelation", f"{float(deep_corr['mean']):.3f}"),
        macro("DeepLibHF", f"{float(deep_lib_hf['mean']):.1f}"),
        macro("JetsonAlgorithmFPS", f"{float(system_algorithm['throughput_fps_mean']):.1f}"),
        macro("JetsonAlgorithmP", f"{float(system_algorithm['compute_p95_ms']):.1f}"),
        macro("JetsonEncodedFPS", f"{float(system_encoded['throughput_fps_mean']):.1f}"),
        macro("JetsonEncodedP", f"{float(system_encoded['compute_p95_ms']):.1f}"),
        macro("RiskAlgorithmDelta", f"{float(risk_algorithm['fps_delta_percent']):+.2f}"),
        macro("RiskAlgorithmPDelta", f"{float(risk_algorithm['p95_delta_ms']):+.2f}"),
        macro("RiskEncodedDelta", f"{float(risk_encoded['fps_delta_percent']):+.2f}"),
        macro("RiskActivation", f"{float(risk_algorithm['risk_activation_percent']):.1f}"),
        macro("QualitativeCases", len(qualitative_rows)),
    ]
    (GENERATED / "final_numbers.tex").write_text(
        "\n".join(macros) + "\n", encoding="utf-8"
    )
    provenance = {
        "candidate_config_sha256": frozen["candidate_config_sha256"],
        "implementation_sha256": frozen["implementation_sha256"],
        "protocol_sha256": frozen["protocol_sha256"],
        "motionstab_result": str(quality.relative_to(REPO_ROOT)),
        "deepstab_result": str(heldout.relative_to(REPO_ROOT)),
        "jetson_result": str(system),
        "jetson_ablation_result": str(ablation),
        "generated_sources": {
            name: {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for name, path in sources.items()
        },
    }
    (GENERATED / "final_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Final manuscript assets: {GENERATED}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

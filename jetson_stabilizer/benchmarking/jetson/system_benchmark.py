"""Run the prerecorded multi-resolution Jetson systems benchmark."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from jetson_stabilizer.datasets import require_motionstab
from jetson_stabilizer.benchmarking.paper.study import ROOT, require_frozen_development
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--risk-ablation",
        action="store_true",
        help="paired 720p QuickRotation risk-disabled/risk-enabled benchmark",
    )
    return parser.parse_args()


def require_heldout_quality_pass() -> None:
    frozen = require_frozen_development()
    decision_path = ROOT / "heldout" / "decision.json"
    if not decision_path.is_file():
        raise SystemExit("Held-out quality decision is missing; systems run is locked.")
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if (
        not decision.get("passed")
        or decision.get("implementation_sha256") != frozen["implementation_sha256"]
        or decision.get("protocol_sha256") != frozen["protocol_sha256"]
    ):
        raise SystemExit("Held-out quality result failed or is stale; systems run is locked.")


def require_clock_proof() -> Path:
    proof = REPO_ROOT / "jetson-clocks-show.txt"
    if not proof.is_file():
        raise SystemExit(
            "Missing jetson-clocks-show.txt. Run 'sudo jetson_clocks' and "
            "'sudo jetson_clocks --show | tee jetson-clocks-show.txt' first."
        )
    text = proof.read_text(encoding="utf-8", errors="replace")
    if (
        "Machine:NVIDIA Jetson" not in text
        or "GPU MinFreq=" not in text
        or "NV Power Mode: 25W" not in text
    ):
        raise SystemExit("jetson-clocks-show.txt is not a valid Jetson clock report.")
    locked_pairs = []
    for line in text.splitlines():
        if line.startswith("cpu") or line.startswith("GPU "):
            match = re.search(r"MinFreq=(\d+) MaxFreq=(\d+)", line)
            if match:
                locked_pairs.append((int(match.group(1)), int(match.group(2))))
    if len(locked_pairs) < 2 or any(low != high for low, high in locked_pairs):
        raise SystemExit(
            "The clock report does not show fixed CPU/GPU clocks. Run "
            "'sudo jetson_clocks' again."
        )
    return proof


def main() -> int:
    args = parse_args()
    use_project_environment()
    require_heldout_quality_pass()
    clock_proof = require_clock_proof()
    dataset = require_motionstab()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = "system_risk_ablation" if args.risk_ablation else "system"
    result_dir = REPO_ROOT / "results" / f"{run_name}_{stamp}"
    source = dataset.workload_video
    if args.risk_ablation:
        preferred = dataset.root / "QuickRotation" / "0-unstab.mp4"
        quick_rotation = tuple(
            video
            for video in dataset.unstable_videos
            if video.parent.name == "QuickRotation"
        )
        source = preferred if preferred.is_file() else quick_rotation[0]
    environment = os.environ.copy()
    environment["RESULT_DIR"] = str(result_dir)
    environment["CONFIG"] = str(
        REPO_ROOT / "configs" / "jetson_risk_aware.yaml"
    )
    environment["PROFILE_LABEL"] = "risk"
    environment["CLOCKS_PROOF"] = str(clock_proof)
    if args.risk_ablation:
        environment.update(
            WORKLOAD_LABELS="720p",
            EXECUTION_MODES="algorithm encoded",
            REPEATS="5",
            MAX_FRAMES="0",
            IDLE_SECONDS="30",
            SOAK_MINUTES="0",
        )
    if args.risk_ablation:
        environment["PROFILE_CONFIGS"] = " ".join(
            (
                f"risk-off={REPO_ROOT / 'configs' / 'jetson_nano.yaml'}",
                f"risk-on={REPO_ROOT / 'configs' / 'jetson_risk_aware.yaml'}",
            )
        )
    completed = subprocess.run(
        [
            "bash",
            str(
                REPO_ROOT
                / "jetson_stabilizer"
                / "benchmarking"
                / "run_multires_system_benchmark.sh"
            ),
            str(source),
        ],
        cwd=REPO_ROOT,
        env=environment,
        check=False,
    )
    if completed.returncode:
        return completed.returncode
    if args.risk_ablation:
        comparison = subprocess.run(
            [
                sys.executable,
                "-m",
                "jetson_stabilizer.benchmarking.jetson.compare_jetson_risk",
                str(result_dir),
            ],
            cwd=REPO_ROOT,
            check=False,
        )
        if comparison.returncode:
            (result_dir / "status.txt").write_text(
                f"result_dir={result_dir}\nstatus=failed-risk-comparison\n",
                encoding="utf-8",
            )
            return comparison.returncode
    print(f"Complete systems benchmark: {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Zero-argument real-dataset quality and Jetson systems benchmark."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime

from jetson_stabilizer.datasets import require_motionstab
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


def run(command: list[str], environment: dict[str, str] | None = None) -> None:
    completed = subprocess.run(command, cwd=REPO_ROOT, env=environment, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def main() -> int:
    use_project_environment()
    dataset = require_motionstab()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_root = REPO_ROOT / "results" / f"benchmark_{stamp}"
    manifest = result_root / "motionstab.csv"
    result_root.mkdir(parents=True, exist_ok=True)

    python = str(REPO_ROOT / ".venv" / "bin" / "python")
    run(
        [
            python,
            "-m",
            "jetson_stabilizer.benchmarking.build_manifest",
            str(dataset.root),
            "--output",
            str(manifest),
        ]
    )

    print(f"Hardware workload: {dataset.workload_video}", flush=True)
    environment = os.environ.copy()
    environment["RESULT_DIR"] = str(result_root / "system")
    run(
        [
            "bash",
            str(
                REPO_ROOT
                / "jetson_stabilizer"
                / "benchmarking"
                / "run_system_benchmark.sh"
            ),
            str(dataset.workload_video),
        ],
        environment,
    )

    if os.environ.get("JETSONSTAB_QUICK") != "1":
        print("Running full paired-video quality evaluation...", flush=True)
        environment = os.environ.copy()
        environment["MANIFEST"] = str(manifest)
        environment["RESULT_DIR"] = str(result_root / "quality")
        run(
            [
                "bash",
                str(
                    REPO_ROOT
                    / "jetson_stabilizer"
                    / "benchmarking"
                    / "run_quality_benchmark.sh"
                ),
            ],
            environment,
        )

    (result_root / "status.txt").write_text("status=complete\n", encoding="utf-8")
    print(f"Complete benchmark: {result_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

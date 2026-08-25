"""Run the prerecorded multi-resolution Jetson systems benchmark."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime

from jetson_stabilizer.datasets import require_motionstab
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


def main() -> int:
    use_project_environment()
    dataset = require_motionstab()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = REPO_ROOT / "results" / f"system_{stamp}"
    environment = os.environ.copy()
    environment["RESULT_DIR"] = str(result_dir)
    environment["CONFIG"] = str(
        REPO_ROOT / "configs" / "jetson_risk_aware.yaml"
    )
    environment["PROFILE_LABEL"] = "risk"
    completed = subprocess.run(
        [
            "bash",
            str(
                REPO_ROOT
                / "jetson_stabilizer"
                / "benchmarking"
                / "run_multires_system_benchmark.sh"
            ),
            str(dataset.workload_video),
        ],
        cwd=REPO_ROOT,
        env=environment,
        check=False,
    )
    if completed.returncode:
        return completed.returncode
    print(f"Complete systems benchmark: {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Zero-argument prerecorded-video demo: copy a video in, then run this file."""

from __future__ import annotations

import subprocess
import sys

from jetson_stabilizer.workflows import (
    REPO_ROOT,
    require_input_video,
    selected_profile,
    use_project_environment,
)


def main() -> int:
    use_project_environment()
    video = require_input_video()
    profile, config = selected_profile()
    output = REPO_ROOT / "outputs" / "demo"
    print(f"Profile: {profile}", flush=True)
    print(f"Outputs: {output}", flush=True)
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "jetson_stabilizer.benchmarking.render_demo",
            "--input",
            str(video),
            "--config",
            str(config),
            "--output-dir",
            str(output),
        ],
        cwd=REPO_ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())

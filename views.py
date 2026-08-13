"""Render representative side-by-side MotionStab videos without a camera."""

from __future__ import annotations

import subprocess

from jetson_stabilizer.datasets import require_motionstab
from jetson_stabilizer.workflows import REPO_ROOT, use_project_environment


def main() -> int:
    use_project_environment()
    dataset = require_motionstab()
    python = str(REPO_ROOT / ".venv" / "bin" / "python")
    for category in dataset.categories:
        videos = [video for video in dataset.unstable_videos if video.parent.name == category]
        preferred = next((video for video in videos if video.name == "0-unstab.mp4"), videos[0])
        output_dir = REPO_ROOT / "outputs" / "views" / category
        print(f"Rendering {category}: {preferred}", flush=True)
        completed = subprocess.run(
            [
                python,
                "-m",
                "jetson_stabilizer.benchmarking.render_demo",
                "--input",
                str(preferred),
                "--config",
                str(REPO_ROOT / "configs" / "jetson_nano.yaml"),
                "--output-dir",
                str(output_dir),
            ],
            cwd=REPO_ROOT,
            check=False,
        )
        if completed.returncode:
            return completed.returncode
    print(f"Comparison videos: {REPO_ROOT / 'outputs' / 'views'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

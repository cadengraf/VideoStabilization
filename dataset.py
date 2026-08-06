"""Download and validate the official real-video benchmark dataset."""

from __future__ import annotations

from jetson_stabilizer.datasets import download_motionstab
from jetson_stabilizer.workflows import use_project_environment


def main() -> int:
    use_project_environment()
    dataset = download_motionstab()
    print(f"Ready: {len(dataset.unstable_videos)} paired videos in {dataset.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

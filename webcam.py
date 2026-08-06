"""Zero-argument default-camera launcher; never used by the offline workflows."""

from __future__ import annotations

import subprocess
import sys

from jetson_stabilizer.workflows import (
    REPO_ROOT,
    selected_profile,
    use_project_environment,
)


def main() -> int:
    use_project_environment()
    profile, config = selected_profile()
    print(
        f"Opening the default camera with the {profile} profile. Press q to quit.",
        flush=True,
    )
    return subprocess.call(
        [sys.executable, "-m", "jetson_stabilizer", "--config", str(config)],
        cwd=REPO_ROOT,
    )


if __name__ == "__main__":
    raise SystemExit(main())

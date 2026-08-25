"""Run the leakage-safe development benchmark with live terminal output."""

from __future__ import annotations

from jetson_stabilizer.benchmarking.study import develop
from jetson_stabilizer.workflows import use_project_environment


def main() -> int:
    use_project_environment()
    return 0 if develop() else 2


if __name__ == "__main__":
    raise SystemExit(main())

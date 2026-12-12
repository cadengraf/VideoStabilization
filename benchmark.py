"""Prepare, run, or analyze a matched benchmark using configs/hardware/benchmark.yaml."""

from __future__ import annotations

from jetson_stabilizer.benchmarking.jetson.workflow import main as run_workflow
from jetson_stabilizer.workflows import use_project_environment


def main() -> int:
    use_project_environment()
    return run_workflow()


if __name__ == "__main__":
    raise SystemExit(main())

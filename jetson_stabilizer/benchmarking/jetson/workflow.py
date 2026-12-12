"""Config-driven preparation, execution, and analysis of matched benchmarks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import yaml

from jetson_stabilizer.benchmarking.jetson.frozen_jetson import prepare, verify

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/hardware/benchmark.yaml"
FIELDS = {"bundle", "regular", "quick_rotation", "clocks", "repeats"}


def load_settings(path: Path) -> dict:
    """Resolve paths against the settings file, independently of shell cwd."""
    path = path.expanduser().resolve()
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict):
        raise ValueError("Benchmark config must contain a mapping")
    unknown = set(values) - FIELDS
    missing = FIELDS - set(values)
    if unknown or missing:
        raise ValueError(
            f"Unknown settings: {sorted(unknown)}; missing: {sorted(missing)}"
        )
    repeats = values["repeats"]
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    for name in FIELDS - {"repeats"}:
        if not isinstance(values[name], str) or not values[name].strip():
            raise ValueError(f"{name} must be a nonempty path")
        resolved = Path(values[name]).expanduser()
        values[name] = (
            resolved if resolved.is_absolute() else path.parent / resolved
        ).resolve()
    return values


def build_command(stage: str, settings: dict) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "jetson_stabilizer.benchmarking.jetson.causal_compare",
        stage,
        "--bundle",
        str(settings["bundle"]),
        "--regular",
        str(settings["regular"]),
        "--quick-rotation",
        str(settings["quick_rotation"]),
    ]
    if stage == "run":
        command += [
            "--clocks",
            str(settings["clocks"]),
            "--repeats",
            str(settings["repeats"]),
        ]
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "analyze"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        bundle = settings["bundle"]
        if args.stage == "prepare":
            prepare(bundle)
            return 0
        verify(bundle)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(bundle / "source")
        # Working directory and import path both select the snapshot, avoiding
        # the package-shadowing failure of launching from another checkout.
        return subprocess.run(
            build_command(args.stage, settings),
            cwd=bundle / "source",
            env=environment,
            check=False,
        ).returncode
    except (ValueError, OSError) as error:
        parser.exit(2, f"Benchmark: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())

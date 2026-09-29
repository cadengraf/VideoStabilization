"""Run JetsonStab using the human-editable root config.yaml."""

from __future__ import annotations

import argparse

from jetson_stabilizer.cli import run
from jetson_stabilizer.workflows import (
    APPLICATION_CONFIG,
    load_application_config,
    use_project_environment,
)


def main() -> int:
    use_project_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=APPLICATION_CONFIG, help="application YAML settings"
    )
    args = parser.parse_args()
    path, config = load_application_config(args.config)
    print(f"Config: {path}", flush=True)
    print(f"Source: {config.capture.source}", flush=True)
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

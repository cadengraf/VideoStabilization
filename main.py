"""Run JetsonStab using the human-editable root config.yaml."""

from __future__ import annotations

from jetson_stabilizer.cli import run
from jetson_stabilizer.workflows import load_application_config, use_project_environment


def main() -> int:
    use_project_environment()
    path, config = load_application_config()
    print(f"Config: {path}", flush=True)
    print(f"Source: {config.capture.source}", flush=True)
    run(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

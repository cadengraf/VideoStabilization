"""Small, zero-argument workflow helpers for the public entry points."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import StabilizerConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
APPLICATION_CONFIG = REPO_ROOT / "config.yaml"


def use_project_environment() -> None:
    """Re-execute a public launcher in .venv when make setup created it."""
    venv = REPO_ROOT / ".venv"
    venv_python = venv / "bin" / "python"
    if venv_python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])


def _resolve_path(value: str, root: Path) -> str:
    if not value or value.isdigit() or "://" in value or value.startswith("/dev/"):
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (root / path).resolve())


def load_application_config(
    path: str | Path = APPLICATION_CONFIG,
) -> tuple[Path, StabilizerConfig]:
    """Load the one public config and resolve its file paths consistently."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise SystemExit(f"Application config does not exist: {config_path}")
    config = load_config(config_path)
    root = config_path.parent
    config.capture.source = _resolve_path(str(config.capture.source), root)
    config.runtime.output = _resolve_path(config.runtime.output, root)
    config.runtime.side_by_side_output = _resolve_path(config.runtime.side_by_side_output, root)
    config.runtime.metrics_csv = _resolve_path(config.runtime.metrics_csv, root)
    return config_path, config

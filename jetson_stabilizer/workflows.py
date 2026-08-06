"""Small, zero-argument workflow helpers for the public entry points."""

from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIRECTORY = REPO_ROOT / "videos"
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
PROFILE_CONFIGS = {
    "nano": REPO_ROOT / "configs" / "jetson_nano.yaml",
    "balanced": REPO_ROOT / "configs" / "jetson_balanced.yaml",
    "orin_quality": REPO_ROOT / "configs" / "jetson_orin_quality.yaml",
}


def use_project_environment() -> None:
    """Re-execute a public launcher in .venv when make setup created it."""
    venv = REPO_ROOT / ".venv"
    venv_python = venv / "bin" / "python"
    if venv_python.is_file() and Path(sys.prefix).resolve() != venv.resolve():
        os.execv(str(venv_python), [str(venv_python), *sys.argv])


def find_input_video(directory: Path = VIDEO_DIRECTORY) -> Path | None:
    override = os.environ.get("JETSONSTAB_VIDEO")
    if override:
        path = Path(override).expanduser().resolve()
        return path if path.is_file() else None
    preferred = directory / "input.mp4"
    if preferred.is_file():
        return preferred.resolve()
    if not directory.is_dir():
        return None
    candidates = sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    return candidates[0].resolve() if candidates else None


def require_input_video() -> Path:
    video = find_input_video()
    if video is None:
        raise SystemExit(
            "No input video found. Copy one to videos/input.mp4, then run again."
        )
    print(f"Using video: {video}", flush=True)
    return video


def selected_profile() -> tuple[str, Path]:
    name = os.environ.get("JETSONSTAB_PROFILE", "nano")
    try:
        return name, PROFILE_CONFIGS[name]
    except KeyError as error:
        choices = ", ".join(PROFILE_CONFIGS)
        raise SystemExit(
            f"Unknown JETSONSTAB_PROFILE={name!r}. Choose: {choices}"
        ) from error

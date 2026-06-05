"""JSON storage helpers for camera calibration matrices."""

from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_DIR = REPO_ROOT / "callibration_matrices"


def camera_name_to_filename(camera_name: str) -> str:
    """Convert a human camera name into a stable JSON filename."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", camera_name.strip()).strip("_.")
    if not cleaned:
        raise ValueError("Camera name cannot be empty.")
    return f"{cleaned}.json"


def calibration_path(camera_name: str, calibration_dir: Path | str | None = None) -> Path:
    """Return the calibration JSON path for one camera."""
    base_dir = Path(calibration_dir) if calibration_dir is not None else CALIBRATION_DIR
    return base_dir / camera_name_to_filename(camera_name)


def save_calibration(camera_name: str, calibration: dict, calibration_dir: Path | str | None = None) -> Path:
    """Persist one calibration dictionary as JSON."""
    output_path = calibration_path(camera_name, calibration_dir=calibration_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_ready(calibration), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output_path


def load_calibration(camera_name: str, calibration_dir: Path | str | None = None) -> dict:
    """Load one camera calibration dictionary from JSON."""
    input_path = calibration_path(camera_name, calibration_dir=calibration_dir)
    with input_path.open("r", encoding="utf-8") as handle:
        calibration = json.load(handle)
    return {
        **calibration,
        "camera_matrix": np.asarray(calibration["camera_matrix"], dtype=np.float64),
        "dist_coefficients": np.asarray(calibration["dist_coefficients"], dtype=np.float64),
    }


def _json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value

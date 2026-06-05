#!/usr/bin/env python3
"""Interactive camera calibration entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT_DIR = Path(__file__).resolve().parent
SEG_TRACKING_DIR = ROOT_DIR / "seg_tracking"
SRC_DIR = SEG_TRACKING_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.opencv_env import configure_opencv_qt_fonts

configure_opencv_qt_fonts()

from camera_tools.calibration_io import save_calibration
from camera_tools.calibration_session import CalibrationRecorder
from utils.config_loader import load_yaml_config


def parse_args():
    parser = argparse.ArgumentParser(description="Capture a calibration grid and save camera intrinsics as JSON.")
    parser.add_argument(
        "--config",
        default=str(SEG_TRACKING_DIR / "configs" / "camera_calibration.yaml"),
        help="Camera calibration YAML config path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    calibration_config = config.get("camera_calibration", config)

    camera_name = str(calibration_config["camera_name"])
    auto_detect_config = calibration_config.get("auto_detect", {})
    recorder = CalibrationRecorder(
        source=calibration_config.get("source", "webcam"),
        min_samples=int(calibration_config.get("min_samples", 5)),
        try_swapped_grid=bool(calibration_config.get("try_swapped_grid", True)),
        window_name=str(calibration_config.get("window_name", "Camera Calibration")),
        preview_detection=bool(calibration_config.get("preview_detection", True)),
        detection_interval_sec=float(calibration_config.get("detection_interval_sec", 0.25)),
        sample_interval_sec=float(calibration_config.get("sample_interval_sec", 0.35)),
        use_sb_detector=bool(calibration_config.get("use_sb_detector", True)),
        sb_exhaustive=bool(calibration_config.get("sb_exhaustive", False)),
        auto_detect_roi_scale=float(auto_detect_config.get("roi_scale", 0.7)),
        auto_detect_min_columns=int(auto_detect_config.get("min_columns", 4)),
        auto_detect_max_columns=int(auto_detect_config.get("max_columns", 16)),
        auto_detect_min_rows=int(auto_detect_config.get("min_rows", 4)),
        auto_detect_max_rows=int(auto_detect_config.get("max_rows", 12)),
    )

    calibration = recorder.calibrate()
    output_path = save_calibration(
        camera_name,
        calibration,
        calibration_dir=calibration_config.get("calibration_dir"),
    )
    print(f"Saved calibration for '{camera_name}' to {output_path}")
    print(f"Samples: {calibration['samples']}")
    print(f"RMS reprojection error: {calibration['rms_reprojection_error']:.4f}")


if __name__ == "__main__":
    main()

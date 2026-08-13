from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml


@dataclass
class CaptureConfig:
    source: str = "0"
    backend: str = "auto"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fourcc: str = "MJPG"
    buffer_size: int = 1
    threaded: bool = True


@dataclass
class MotionConfig:
    estimate_width: int = 320
    estimate_height: int = 180
    max_features: int = 360
    max_features_per_cell: int = 40
    grid_rows: int = 3
    grid_cols: int = 4
    quality_level: float = 0.01
    min_distance: float = 7.0
    lk_window: int = 21
    lk_levels: int = 3
    fb_check: bool = True
    fb_max_error: float = 1.25
    ransac_threshold: float = 2.0
    ransac_iterations: int = 800
    min_tracks: int = 18
    min_inliers: int = 14
    min_inlier_ratio: float = 0.48
    min_coverage: float = 0.16
    max_reprojection_error: float = 2.5
    max_translation_fraction: float = 0.22
    max_rotation_degrees: float = 15.0
    max_scale_change: float = 0.06
    estimate_scale: bool = False
    center_ignore_fraction: float = 0.0
    phase_fallback: bool = True
    phase_min_response: float = 0.16
    scene_cut_histogram_correlation: float = 0.08
    scene_cut_mean_difference: float = 55.0


@dataclass
class SmoothingConfig:
    min_cutoff_hz: float = 0.55
    derivative_cutoff_hz: float = 1.0
    responsiveness: float = 1.6
    confidence_floor: float = 0.35
    max_correction_fraction: float = 0.12
    max_correction_degrees: float = 8.0
    max_correction_scale: float = 0.08
    reset_after_failures: int = 8
    prediction_decay: float = 0.65
    rotation_intent_enabled: bool = True
    rotation_intent_start_dps: float = 3.0
    rotation_intent_full_dps: float = 10.0
    rotation_intent_translation_start_per_s: float = 0.45
    rotation_intent_translation_full_per_s: float = 1.0
    rotation_intent_cutoff_hz: float = 8.0


@dataclass
class CropConfig:
    min_zoom: float = 1.08
    adaptive: bool = True
    max_zoom: float = 1.22
    padding_pixels: float = 4.0
    release_rate: float = 0.025
    border_mode: str = "reflect"
    constrain_correction: bool = True


@dataclass
class RuntimeConfig:
    preview: bool = True
    side_by_side: bool = True
    preview_scale: float = 0.75
    output: str = ""
    metrics_csv: str = ""
    report_interval_seconds: float = 2.0
    interpolation: str = "linear"
    max_frames: int = 0
    cv_threads: int = 2
    output_backend: str = "auto"
    output_bitrate: int = 8_000_000


@dataclass
class StabilizerConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


_SECTIONS = {
    "capture": CaptureConfig,
    "motion": MotionConfig,
    "smoothing": SmoothingConfig,
    "crop": CropConfig,
    "runtime": RuntimeConfig,
}


def _merge_section(name: str, values: Mapping[str, Any]) -> Any:
    section_type = _SECTIONS[name]
    valid = set(section_type.__dataclass_fields__)
    unknown = sorted(set(values) - valid)
    if unknown:
        raise ValueError(f"Unknown {name} config keys: {', '.join(unknown)}")
    return section_type(**dict(values))


def validate_config(config: StabilizerConfig) -> None:
    capture = config.capture
    motion = config.motion
    smoothing = config.smoothing
    crop = config.crop
    runtime = config.runtime

    if capture.backend not in {
        "auto",
        "opencv",
        "v4l2",
        "gst-usb-mjpeg",
        "gst-usb-yuyv",
        "gst-csi",
        "file",
    }:
        raise ValueError(f"Unsupported capture backend: {capture.backend!r}")
    if capture.width < 2 or capture.height < 2 or capture.fps <= 0:
        raise ValueError("Capture width, height, and fps must be positive")
    if len(capture.fourcc) != 4:
        raise ValueError("capture.fourcc must contain exactly four characters")

    if motion.estimate_width < 64 or motion.estimate_height < 36:
        raise ValueError("Motion-estimation resolution is too small")
    if motion.grid_rows < 1 or motion.grid_cols < 1:
        raise ValueError("Feature grid dimensions must be positive")
    if not 0.0 <= motion.center_ignore_fraction < 0.95:
        raise ValueError("motion.center_ignore_fraction must be in [0, 0.95)")
    for key in ("min_inlier_ratio", "min_coverage", "phase_min_response"):
        if not 0.0 <= getattr(motion, key) <= 1.0:
            raise ValueError(f"motion.{key} must be in [0, 1]")

    if smoothing.min_cutoff_hz <= 0 or smoothing.derivative_cutoff_hz <= 0:
        raise ValueError("Smoothing cutoff frequencies must be positive")
    if not 0.0 <= smoothing.confidence_floor <= 1.0:
        raise ValueError("smoothing.confidence_floor must be in [0, 1]")
    if not 0.0 <= smoothing.prediction_decay <= 1.0:
        raise ValueError("smoothing.prediction_decay must be in [0, 1]")
    if smoothing.rotation_intent_start_dps < 0:
        raise ValueError("smoothing.rotation_intent_start_dps must be nonnegative")
    if smoothing.rotation_intent_full_dps <= smoothing.rotation_intent_start_dps:
        raise ValueError(
            "smoothing.rotation_intent_full_dps must exceed rotation_intent_start_dps"
        )
    if smoothing.rotation_intent_translation_start_per_s < 0:
        raise ValueError(
            "smoothing.rotation_intent_translation_start_per_s must be nonnegative"
        )
    if (
        smoothing.rotation_intent_translation_full_per_s
        <= smoothing.rotation_intent_translation_start_per_s
    ):
        raise ValueError(
            "smoothing.rotation_intent_translation_full_per_s must exceed its start"
        )
    if smoothing.rotation_intent_cutoff_hz <= 0:
        raise ValueError("smoothing.rotation_intent_cutoff_hz must be positive")

    if crop.min_zoom < 1.0 or crop.max_zoom < crop.min_zoom:
        raise ValueError("Crop zoom must satisfy 1 <= min_zoom <= max_zoom")
    if not 0.0 < crop.release_rate <= 1.0:
        raise ValueError("crop.release_rate must be in (0, 1]")
    if crop.border_mode not in {"reflect", "replicate", "constant"}:
        raise ValueError("crop.border_mode must be reflect, replicate, or constant")
    if runtime.interpolation not in {"linear", "lanczos"}:
        raise ValueError("runtime.interpolation must be linear or lanczos")
    if runtime.output_backend not in {"auto", "opencv", "gstreamer"}:
        raise ValueError("runtime.output_backend must be auto, opencv, or gstreamer")
    if runtime.output_bitrate <= 0:
        raise ValueError("runtime.output_bitrate must be positive")


def load_config(path: str | Path | None = None) -> StabilizerConfig:
    config = StabilizerConfig()
    if path is None:
        validate_config(config)
        return config

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {config_path} must contain a YAML mapping")
    unknown_sections = sorted(set(raw) - set(_SECTIONS))
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {', '.join(unknown_sections)}")

    for name, section_type in _SECTIONS.items():
        values = raw.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"Config section {name!r} must be a mapping")
        setattr(config, name, _merge_section(name, values) if values else section_type())
    validate_config(config)
    return config


def config_dict(config: StabilizerConfig) -> Dict[str, Any]:
    return asdict(config)

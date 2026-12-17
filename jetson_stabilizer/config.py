from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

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
    lock_autofocus: bool = True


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
    persist_features: bool = False
    motion_prior_lk: bool = False
    prior_seeded_retry: bool = False
    adaptive_resolution: bool = False
    hard_estimate_width: int = 480
    hard_estimate_height: int = 270
    retry_below_confidence: float = 0.55
    retry_below_inliers: int = 20
    balanced_ransac: bool = False
    balanced_prior_weight: float = 0.02
    zoom_detection: bool = False
    zoom_detection_threshold: float = 0.012
    zoom_confirm_frames: int = 2
    persistence_min_fraction: float = 0.55
    persistence_min_coverage: float = 0.50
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
    # Fraction of frame height at the bottom where new features are not detected.
    bottom_ignore_fraction: float = 0.0
    phase_fallback: bool = True
    phase_min_response: float = 0.16
    scene_cut_histogram_correlation: float = 0.08
    scene_cut_mean_difference: float = 55.0
    # Correspondence source. "features": sparse corners tracked with pyramidal
    # LK (default). "dis": OpenCV DIS dense optical flow sampled on a regular
    # grid every dense_grid_step estimate pixels; everything after the
    # correspondences (RANSAC fit, quality gates, phase fallback, guard) is
    # shared. Selected on development data by
    # configs/experiments/dev_learned_motion_jetson.yaml.
    backend: str = "features"
    dense_preset: str = "ultrafast"
    dense_grid_step: int = 8


@dataclass
class SmoothingConfig:
    min_cutoff_hz: float = 0.55
    derivative_cutoff_hz: float = 1.0
    responsiveness: float = 1.6
    translation_min_cutoff_hz: float = 0.0
    x_min_cutoff_hz: float = 0.0
    y_min_cutoff_hz: float = 0.0
    rotation_min_cutoff_hz: float = 0.0
    translation_responsiveness: float = 0.0
    x_responsiveness: float = 0.0
    y_responsiveness: float = 0.0
    rotation_responsiveness: float = 0.0
    predictive_enabled: bool = False
    predictive_alpha: float = 0.45
    predictive_beta: float = 0.04
    predictive_intent_gain: float = 0.20
    adaptive_kalman_enabled: bool = False
    kalman_translation_process_std: float = 0.50
    kalman_rotation_process_std: float = 0.35
    kalman_scale_process_std: float = 0.25
    kalman_translation_measurement_std: float = 0.002
    kalman_rotation_measurement_std: float = 0.003
    kalman_scale_measurement_std: float = 0.004
    kalman_turn_process_gain: float = 3.0
    intent_window_enabled: bool = False
    intent_window_length: int = 5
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
    intent_coherence_enabled: bool = False
    intent_velocity_cutoff_hz: float = 1.25
    intent_speed_cutoff_hz: float = 2.5
    intent_coherence_floor: float = 0.55
    intent_coherence_min_multiplier: float = 0.5
    # "one-euro" (default) filters the path causally. "window" replaces the
    # filtered pose with a Gaussian average of the raw path over
    # window_past_frames past and window_lookahead_frames future frames; with
    # lookahead L the output is delayed by L frames (StabilizationPipeline
    # returns None while filling and flush() emits the tail). The one-euro
    # state still runs so rotation_intent feeds the risk controller.
    # window_intent_adaptive narrows sigma during turns the way one-euro raises
    # its cutoff (towards rotation_intent_cutoff_hz).
    # configs/experiments/dev_engine_window_smoother.yaml
    mode: str = "one-euro"
    window_sigma_frames: float = 10.0
    window_past_frames: int = 30
    window_lookahead_frames: int = 0
    window_intent_adaptive: bool = False


@dataclass
class CropConfig:
    min_zoom: float = 1.08
    adaptive: bool = True
    max_zoom: float = 1.22
    padding_pixels: float = 4.0
    release_rate: float = 0.025
    border_mode: str = "reflect"
    constrain_correction: bool = True
    cache_fraction: bool = False
    rotation_priority: bool = False
    rotation_priority_strength: float = 1.0
    rotation_priority_min_degrees: float = 0.1
    smooth_rotation_fraction: bool = False
    rotation_fraction_fall_step: float = 0.08
    rotation_fraction_rise_step: float = 0.08
    rotation_fraction_max_bonus: float = 0.20
    zoom_hysteresis: float = 0.0
    zoom_attack_step: float = 0.0
    temporal_fill: bool = False
    temporal_fill_render: bool = True
    temporal_fill_zoom_cap: float = 0.0
    temporal_fill_feather_pixels: int = 0


@dataclass
class RiskConfig:
    """Causal safeguard for globally coherent correction attenuation."""

    enabled: bool = False
    minimum_turn_intent: float = 0.30
    acceleration_floor_px: float = 0.35
    excess_acceleration_scale: float = 1.0
    projection_pressure_weight: float = 0.75
    full_strength_score: float = 0.15
    score_attack_rate: float = 0.15
    score_release_rate: float = 0.03
    velocity_weight: float = 0.30
    retention_weight: float = 0.04
    minimum_retention: float = 0.0
    attack_rate: float = 0.03
    release_rate: float = 0.015
    grid_steps: int = 11


@dataclass
class TurnGateConfig:
    """Optional correction attenuation during coherent turns or crop pressure."""

    enabled: bool = False
    window: int = 5
    minimum_samples: int = 3
    start_dps: float = 6.0
    full_dps: float = 18.0
    minimum_consistency: float = 0.75
    crop_pressure_start: float = 0.35
    crop_pressure_full: float = 0.65
    minimum_retention: float = 0.75
    attack_step: float = 0.06
    release_step: float = 0.025


@dataclass
class ForegroundConfig:
    """Live-only background consensus; paper rendering can disable this stage."""

    enabled: bool = True
    # False keeps the guard estimator's round-robin feature selection but skips
    # its rejections. It lowered HF on NUS Running and NUS Crowd
    # (configs/experiments/guard_rejection_mode.yaml), so the default stays on.
    guard_decisions: bool = True
    hold_ambiguous_motion: bool = False
    # What a guard rejection does to the camera path. "reset" (before
    # 2026-12-01) restarts it like a scene cut; "hold" keeps it with a zero
    # step; "predict" treats the rejection like a tracking failure (decayed
    # constant-velocity step, reset only after smoothing.reset_after_failures
    # in a row). predict passed the NUS held-out test
    # (configs/experiments/guard_rejection_mode.yaml).
    rejection_mode: str = "predict"
    # Model the tile votes are checked against. "applied" is the step used for
    # correction (scale dropped unless motion.estimate_scale); "fitted" is the
    # similarity as estimated, so a real zoom is not mistaken for foreground.
    # fitted gained +8 HF on MotionStab Zooming but had no detectable effect on
    # NUS held-out (configs/experiments/guard_consensus_model.yaml), so applied stays default.
    consensus_model: str = "applied"
    minimum_cells: int = 5
    minimum_rows: int = 2
    minimum_columns: int = 3
    maximum_cell_fraction: float = 0.45
    minimum_guarded_motion_px: float = 1.5
    phase_disagreement_px: float = 2.5
    minimum_tile_response: float = 0.08
    tile_model_error_px: float = 1.75
    tile_identity_motion_px: float = 0.80
    minimum_tile_votes: int = 4
    tile_vote_margin: int = 2
    strong_consensus_bypass_enabled: bool = False
    strong_consensus_ratio: float = 0.90
    strong_consensus_coverage: float = 0.50
    strong_consensus_max_error: float = 1.0


@dataclass
class HybridConfig:
    """Continuous XFeat primitives fused into the classical estimator."""

    enabled: bool = False
    model_path: str = ""
    device: str = "cuda"
    strict_device: bool = True
    gpu_index: int = 0
    top_k: int = 128
    detection_threshold: float = 0.05
    minimum_similarity: float = 0.82
    maximum_matches: int = 64
    maximum_matches_per_cell: int = 8
    minimum_matches: int = 8
    deduplication_radius: float = 3.0
    local_consistency_radius: float = 28.0
    maximum_displacement_disagreement: float = 2.0


@dataclass
class RuntimeConfig:
    preview: bool = True
    side_by_side: bool = True
    preview_scale: float = 0.75
    output: str = ""
    side_by_side_output: str = ""  # also record original | stabilized side by side
    metrics_csv: str = ""
    report_interval_seconds: float = 2.0
    interpolation: str = "linear"
    max_frames: int = 0
    cv_threads: int = 2
    output_backend: str = "auto"
    output_bitrate: int = 8_000_000
    warp_backend: str = "cpu"


@dataclass
class StabilizerConfig:
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    turn_gate: TurnGateConfig = field(default_factory=TurnGateConfig)
    foreground: ForegroundConfig = field(default_factory=ForegroundConfig)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


_SECTIONS = {
    "capture": CaptureConfig,
    "motion": MotionConfig,
    "smoothing": SmoothingConfig,
    "crop": CropConfig,
    "risk": RiskConfig,
    "turn_gate": TurnGateConfig,
    "foreground": ForegroundConfig,
    "hybrid": HybridConfig,
    "runtime": RuntimeConfig,
}


PROFILE_DIRECTORY = Path(__file__).resolve().parent / "profiles"
# Old names keep working: zero_delay_wide was renamed instantstab on 2026-12-14.
# Default profile for every entry point (CLI, Python API, config.yaml without a profile line).
DEFAULT_PROFILE = "instantstab"
PROFILE_ALIASES = {"default": "instantstab", "risk": "jetson", "zero_delay_wide": "instantstab"}


def profile_path(profile: str = DEFAULT_PROFILE) -> Path:
    """Return the installed path for a named deployment profile."""
    name = PROFILE_ALIASES.get(profile, profile)
    if not name or Path(name).name != name:
        raise ValueError(f"Invalid profile name: {profile!r}")
    path = PROFILE_DIRECTORY / f"{name}.yaml"
    if not path.is_file():
        available = ", ".join(
            item.stem for item in sorted(PROFILE_DIRECTORY.glob("*.yaml"))
        )
        raise ValueError(f"Unknown JetsonStab profile {profile!r}. Available: {available}")
    return path


def validate_config(config: StabilizerConfig) -> None:
    capture = config.capture
    motion = config.motion
    smoothing = config.smoothing
    crop = config.crop
    risk = config.risk
    turn_gate = config.turn_gate
    foreground = config.foreground
    hybrid = config.hybrid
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
    if motion.hard_estimate_width < motion.estimate_width or motion.hard_estimate_height < motion.estimate_height:
        raise ValueError("Hard-frame estimation resolution must be at least the base resolution")
    if not 0.0 <= motion.retry_below_confidence <= 1.0 or motion.retry_below_inliers < 0:
        raise ValueError("Invalid adaptive-resolution retry threshold")
    if motion.balanced_prior_weight < 0 or motion.zoom_detection_threshold <= 0 or motion.zoom_confirm_frames < 1:
        raise ValueError("Invalid balanced RANSAC or zoom-detection setting")
    if motion.ransac_iterations < 1:
        raise ValueError("motion.ransac_iterations must be positive")
    if motion.backend not in {"features", "dis"}:
        raise ValueError("motion.backend must be 'features' or 'dis'")
    if motion.dense_preset not in {"ultrafast", "fast", "medium"}:
        raise ValueError("motion.dense_preset must be ultrafast, fast, or medium")
    if motion.dense_grid_step < 2:
        raise ValueError("motion.dense_grid_step must be at least 2")
    if motion.grid_rows < 1 or motion.grid_cols < 1:
        raise ValueError("Feature grid dimensions must be positive")
    if not 0.0 <= motion.center_ignore_fraction < 0.95:
        raise ValueError("motion.center_ignore_fraction must be in [0, 0.95)")
    if not 0.0 <= motion.bottom_ignore_fraction <= 0.5:
        raise ValueError("motion.bottom_ignore_fraction must be in [0, 0.5]")
    if not 0.0 < motion.persistence_min_fraction <= 1.0:
        raise ValueError("motion.persistence_min_fraction must be in (0, 1]")
    if not 0.0 <= motion.persistence_min_coverage <= 1.0:
        raise ValueError("motion.persistence_min_coverage must be in [0, 1]")
    for key in ("min_inlier_ratio", "min_coverage", "phase_min_response"):
        if not 0.0 <= getattr(motion, key) <= 1.0:
            raise ValueError(f"motion.{key} must be in [0, 1]")

    if smoothing.min_cutoff_hz <= 0 or smoothing.derivative_cutoff_hz <= 0:
        raise ValueError("Smoothing cutoff frequencies must be positive")
    for key in (
        "translation_min_cutoff_hz", "x_min_cutoff_hz", "y_min_cutoff_hz",
        "rotation_min_cutoff_hz", "translation_responsiveness",
        "x_responsiveness", "y_responsiveness", "rotation_responsiveness",
    ):
        if getattr(smoothing, key) < 0:
            raise ValueError(f"smoothing.{key} must be nonnegative")
    if not 0.0 <= smoothing.confidence_floor <= 1.0:
        raise ValueError("smoothing.confidence_floor must be in [0, 1]")
    if not 0.0 < smoothing.predictive_alpha <= 1.0 or not 0.0 <= smoothing.predictive_beta <= 1.0:
        raise ValueError("Invalid predictive filter gain")
    if smoothing.predictive_intent_gain < 0 or smoothing.intent_window_length < 3:
        raise ValueError("Invalid predictive intent setting")
    if smoothing.adaptive_kalman_enabled and smoothing.predictive_enabled:
        raise ValueError("Select either adaptive Kalman or predictive alpha-beta smoothing")
    for key in (
        "kalman_translation_process_std", "kalman_rotation_process_std",
        "kalman_scale_process_std", "kalman_translation_measurement_std",
        "kalman_rotation_measurement_std", "kalman_scale_measurement_std",
    ):
        if getattr(smoothing, key) <= 0:
            raise ValueError(f"smoothing.{key} must be positive")
    if smoothing.kalman_turn_process_gain < 0:
        raise ValueError("smoothing.kalman_turn_process_gain must be nonnegative")
    if not 0.0 <= smoothing.prediction_decay <= 1.0:
        raise ValueError("smoothing.prediction_decay must be in [0, 1]")
    if smoothing.mode not in {"one-euro", "window"}:
        raise ValueError("smoothing.mode must be one-euro or window")
    if smoothing.window_sigma_frames <= 0:
        raise ValueError("smoothing.window_sigma_frames must be positive")
    if smoothing.window_past_frames < 0 or not 0 <= smoothing.window_lookahead_frames <= 30:
        raise ValueError("smoothing window frames must be >= 0 and lookahead <= 30")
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
    if (
        smoothing.intent_velocity_cutoff_hz <= 0
        or smoothing.intent_speed_cutoff_hz <= 0
    ):
        raise ValueError("Smoothing intent cutoff frequencies must be positive")
    if not 0.0 <= smoothing.intent_coherence_floor < 1.0:
        raise ValueError("smoothing.intent_coherence_floor must be in [0, 1)")

    if not 0.0 < smoothing.intent_coherence_min_multiplier <= 1.0:
        raise ValueError("smoothing.intent_coherence_min_multiplier must be in (0, 1]")

    if crop.min_zoom < 1.0 or crop.max_zoom < crop.min_zoom:
        raise ValueError("Crop zoom must satisfy 1 <= min_zoom <= max_zoom")
    if not 0.0 < crop.release_rate <= 1.0:
        raise ValueError("crop.release_rate must be in (0, 1]")
    if crop.border_mode not in {"reflect", "replicate", "constant"}:
        raise ValueError("crop.border_mode must be reflect, replicate, or constant")
    if crop.zoom_hysteresis < 0 or crop.zoom_attack_step < 0:
        raise ValueError("Crop zoom hysteresis and attack step must be nonnegative")
    if not 0.0 <= crop.rotation_priority_strength <= 1.0:
        raise ValueError("crop.rotation_priority_strength must be in [0, 1]")
    if crop.rotation_priority_min_degrees < 0:
        raise ValueError("crop.rotation_priority_min_degrees must be nonnegative")
    if crop.rotation_priority and crop.smooth_rotation_fraction:
        raise ValueError("Choose one crop rotation allocation mode")
    if not 0.0 < crop.rotation_fraction_fall_step <= 1.0:
        raise ValueError("crop.rotation_fraction_fall_step must be in (0, 1]")
    if not 0.0 < crop.rotation_fraction_rise_step <= 1.0:
        raise ValueError("crop.rotation_fraction_rise_step must be in (0, 1]")
    if not 0.0 <= crop.rotation_fraction_max_bonus <= 1.0:
        raise ValueError("crop.rotation_fraction_max_bonus must be in [0, 1]")
    if crop.temporal_fill_zoom_cap and not 1.0 <= crop.temporal_fill_zoom_cap <= crop.max_zoom:
        raise ValueError("Temporal fill zoom cap must be between 1 and crop.max_zoom")
    if crop.temporal_fill_feather_pixels < 0:
        raise ValueError("Temporal fill feather width must be nonnegative")
    if not 0.0 <= risk.minimum_turn_intent < 1.0:
        raise ValueError("risk.minimum_turn_intent must be in [0, 1)")
    if risk.acceleration_floor_px <= 0 or risk.excess_acceleration_scale <= 0:
        raise ValueError("risk acceleration parameters must be positive")
    if risk.projection_pressure_weight < 0:
        raise ValueError("risk.projection_pressure_weight must be nonnegative")
    if risk.full_strength_score <= 0:
        raise ValueError("risk.full_strength_score must be positive")
    if not 0.0 < risk.score_attack_rate <= 1.0:
        raise ValueError("risk.score_attack_rate must be in (0, 1]")
    if not 0.0 < risk.score_release_rate <= 1.0:
        raise ValueError("risk.score_release_rate must be in (0, 1]")
    if risk.velocity_weight < 0 or risk.retention_weight < 0:
        raise ValueError("risk objective weights must be nonnegative")
    if not 0.0 <= risk.minimum_retention <= 1.0:
        raise ValueError("risk.minimum_retention must be in [0, 1]")
    if not 0.0 < risk.attack_rate <= 1.0 or not 0.0 < risk.release_rate <= 1.0:
        raise ValueError("risk attack/release rates must be in (0, 1]")
    if risk.grid_steps < 3:
        raise ValueError("risk.grid_steps must be at least 3")
    if turn_gate.window < 1 or not 1 <= turn_gate.minimum_samples <= turn_gate.window:
        raise ValueError("turn_gate samples must fit within its positive window")
    if turn_gate.start_dps < 0 or turn_gate.full_dps <= turn_gate.start_dps:
        raise ValueError("turn_gate.full_dps must exceed nonnegative start_dps")
    if not 0.0 <= turn_gate.minimum_consistency <= 1.0:
        raise ValueError("turn_gate.minimum_consistency must be in [0, 1]")
    if not 0.0 <= turn_gate.crop_pressure_start < turn_gate.crop_pressure_full <= 1.0:
        raise ValueError("turn_gate crop pressure thresholds must increase within [0, 1]")
    if not 0.0 < turn_gate.minimum_retention <= 1.0:
        raise ValueError("turn_gate.minimum_retention must be in (0, 1]")
    if not 0.0 < turn_gate.attack_step <= 1.0 or not 0.0 < turn_gate.release_step <= 1.0:
        raise ValueError("turn_gate attack/release steps must be in (0, 1]")
    if min(
        foreground.minimum_cells,
        foreground.minimum_rows,
        foreground.minimum_columns,
    ) < 1:
        raise ValueError("foreground support counts must be positive")
    if hybrid.device not in {"auto", "cpu", "cuda"}:
        raise ValueError("hybrid.device must be auto, cpu, or cuda")
    if hybrid.gpu_index < 0 or hybrid.top_k < 1:
        raise ValueError("hybrid GPU index must be nonnegative and top_k positive")
    if not 0.0 <= hybrid.detection_threshold <= 1.0:
        raise ValueError("hybrid.detection_threshold must be in [0, 1]")
    if not 0.0 <= hybrid.minimum_similarity <= 1.0:
        raise ValueError("hybrid.minimum_similarity must be in [0, 1]")
    if min(
        hybrid.maximum_matches,
        hybrid.maximum_matches_per_cell,
        hybrid.minimum_matches,
    ) < 1:
        raise ValueError("hybrid correspondence counts must be positive")
    if hybrid.minimum_matches > hybrid.maximum_matches:
        raise ValueError("hybrid.minimum_matches cannot exceed maximum_matches")
    if hybrid.deduplication_radius < 0:
        raise ValueError("hybrid.deduplication_radius must be nonnegative")
    if min(
        hybrid.local_consistency_radius,
        hybrid.maximum_displacement_disagreement,
    ) < 0.0:
        raise ValueError("hybrid assistance thresholds must be nonnegative")
    if not 0.0 < foreground.maximum_cell_fraction <= 1.0:
        raise ValueError("foreground.maximum_cell_fraction must be in (0, 1]")
    if foreground.minimum_guarded_motion_px < 0.0:
        raise ValueError("foreground.minimum_guarded_motion_px must be nonnegative")
    if foreground.phase_disagreement_px <= 0.0:
        raise ValueError("foreground.phase_disagreement_px must be positive")
    if not 0.0 <= foreground.minimum_tile_response <= 1.0:
        raise ValueError("foreground.minimum_tile_response must be in [0, 1]")
    if (
        foreground.tile_model_error_px <= 0.0
        or foreground.tile_identity_motion_px < 0.0
    ):
        raise ValueError("foreground tile motion thresholds must be positive")
    if foreground.minimum_tile_votes < 1 or foreground.tile_vote_margin < 1:
        raise ValueError("foreground tile vote thresholds must be positive")
    if not 0 <= foreground.strong_consensus_ratio <= 1 or not 0 <= foreground.strong_consensus_coverage <= 1:
        raise ValueError("foreground strong-consensus thresholds must be in [0, 1]")
    if foreground.consensus_model not in {"applied", "fitted"}:
        raise ValueError("foreground.consensus_model must be applied or fitted")
    if foreground.rejection_mode not in {"reset", "hold", "predict"}:
        raise ValueError("foreground.rejection_mode must be reset, hold or predict")
    if foreground.strong_consensus_max_error <= 0:
        raise ValueError("foreground strong-consensus error must be positive")
    if runtime.interpolation not in {"linear", "lanczos"}:
        raise ValueError("runtime.interpolation must be linear or lanczos")
    if runtime.warp_backend not in {"cpu", "cuda", "auto"}:
        raise ValueError("runtime.warp_backend must be cpu, cuda, or auto")
    if runtime.warp_backend == "cuda" and runtime.interpolation == "lanczos":
        raise ValueError("CUDA warp supports linear interpolation in this pipeline")
    if runtime.output_backend not in {"auto", "opencv", "gstreamer"}:
        raise ValueError("runtime.output_backend must be auto, opencv, or gstreamer")
    if runtime.output_bitrate <= 0:
        raise ValueError("runtime.output_bitrate must be positive")


def load_config(path: str | Path | None = None) -> StabilizerConfig:
    """Load YAML settings, optionally inheriting an installed profile.

    A top-level ``profile: jetson`` starts from the complete installed profile;
    section keys in the file then override only the named values. Plain YAML
    files continue to start from dataclass defaults.
    """
    if path is None:
        config = StabilizerConfig()
        validate_config(config)
        return config

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as config_file:
        raw = yaml.safe_load(config_file) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config {config_path} must contain a YAML mapping")
    unknown_sections = sorted(set(raw) - set(_SECTIONS) - {"profile"})
    if unknown_sections:
        raise ValueError(f"Unknown config sections: {', '.join(unknown_sections)}")

    profile = raw.get("profile")
    if "profile" in raw and (not isinstance(profile, str) or not profile):
        raise ValueError("profile must be a nonempty installed profile name")
    config = load_config(profile_path(profile)) if profile else StabilizerConfig()
    for name, values in raw.items():
        if name == "profile":
            continue
        if not isinstance(values, dict):
            raise ValueError(f"Config section {name!r} must be a mapping")
        section = getattr(config, name)
        unknown = sorted(set(values) - set(section.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown {name} config keys: {', '.join(unknown)}")
        for key, value in values.items():
            setattr(section, key, value)
    validate_config(config)
    return config


def config_dict(config: StabilizerConfig) -> dict[str, Any]:
    return asdict(config)


def apply_overrides(
    config: StabilizerConfig, overrides: list[str] | tuple[str, ...]
) -> StabilizerConfig:
    """Apply typed ``section.key=value`` research overrides and revalidate."""
    for specification in overrides:
        if "=" not in specification or "." not in specification.split("=", 1)[0]:
            raise ValueError(
                f"Expected section.key=value override, got {specification!r}"
            )
        target, raw_value = specification.split("=", 1)
        section_name, key = target.split(".", 1)
        if section_name not in _SECTIONS:
            raise ValueError(f"Unknown config section in override: {section_name!r}")
        section = getattr(config, section_name)
        if key not in section.__dataclass_fields__:
            raise ValueError(f"Unknown config override: {target!r}")
        value = yaml.safe_load(raw_value)
        setattr(section, key, value)
    validate_config(config)
    return config

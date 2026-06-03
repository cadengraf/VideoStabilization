"""Helpers for loading and normalizing YAML tracker config files."""

from copy import deepcopy
from pathlib import Path
import sys

import yaml


def default_config_path(root_dir):
    """Return the default top-level config bundle path."""
    return Path(root_dir) / "configs"


def resolve_config_path(root_dir, argv=None):
    """Resolve the requested config path from argv or fall back to the default config bundle."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return default_config_path(root_dir)
    if len(argv) == 2 and argv[0] == "--config":
        return Path(argv[1]).expanduser()
    if len(argv) == 1:
        return Path(argv[0]).expanduser()
    raise ValueError(
        "Usage: python3 vid_track.py [config_path] or python3 vid_track.py --config <config_path> "
        "(config_path may be a YAML file or a config directory)"
    )


def load_yaml_config(config_path):
    """Load one YAML config file or a directory of section YAML files into a dictionary."""
    resolved_path = Path(config_path).expanduser().resolve()
    if resolved_path.is_dir():
        merged = {}
        config_files = sorted(p for p in resolved_path.rglob("*.yaml") if p.is_file())
        if not config_files:
            raise ValueError(f"Config directory '{resolved_path}' does not contain any .yaml files.")
        for config_file in config_files:
            with config_file.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Config file '{config_file}' must contain a top-level mapping.")
            merged = _merge_dicts(merged, loaded)
        merged["_config_path"] = str(resolved_path)
        merged["_config_files"] = [str(path) for path in config_files]
        return merged

    with resolved_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file '{resolved_path}' must contain a top-level mapping.")
    loaded["_config_path"] = str(resolved_path)
    loaded["_config_files"] = [str(resolved_path)]
    return loaded


def _merge_dicts(base, override):
    """Recursively merge one mapping over another."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def apply_fast_preset(config):
    """Apply the fast preset on top of the loaded config."""
    updated = deepcopy(config)
    tracker = updated.setdefault("tracker", {})
    tracker["image_size"] = min(int(tracker.get("image_size", 2048)), 384)
    tracker["reid_model_name"] = "efficientnet_b0"
    tracker["reid_threshold"] = max(float(tracker.get("reid_threshold", 0.5)), 0.62)
    tracker["recovery_reid_threshold"] = max(float(tracker.get("recovery_reid_threshold", 0.6)), 0.78)
    tracker["reid_update_rate"] = min(float(tracker.get("reid_update_rate", 0.1)), 0.05)
    tracker["global_recovery_stride"] = max(int(tracker.get("global_recovery_stride", 2)), 3)
    tracker["global_recovery_min_stale"] = max(int(tracker.get("global_recovery_min_stale", 2)), 3)
    tracker["global_motion_gate"] = min(float(tracker.get("global_motion_gate", 2.5)), 1.8)
    tracker["temporal_memory_update_interval"] = max(int(tracker.get("temporal_memory_update_interval", 18)), 36)
    tracker["temporal_memory_min_continuity"] = max(float(tracker.get("temporal_memory_min_continuity", 0.45)), 0.55)
    return updated


def _normalize_base_tracker(config, loaded_config):
    """Resolve the public base_tracker option into the internal tracker fields."""
    default_fastsam_model = "FastSAM-s.pt"
    default_dinov3_model = "vit_small_patch16_dinov3"
    tracker = config.setdefault("tracker", {})
    loaded_tracker = loaded_config.get("tracker", {}) if isinstance(loaded_config.get("tracker"), dict) else {}

    legacy_backend = loaded_config.get("segmentation_backend", loaded_tracker.get("segmentation_backend"))
    legacy_dinov3_model = loaded_config.get(
        "dinov3_tracking_model_name",
        loaded_tracker.get("dinov3_tracking_model_name"),
    )
    legacy_fastsam_model = loaded_config.get("fastsam_model")

    if "base_tracker" in loaded_config:
        base_tracker = config["base_tracker"]
    elif legacy_backend is not None and str(legacy_backend).strip().lower() == "dinov3":
        base_tracker = legacy_dinov3_model or default_dinov3_model
    elif legacy_backend is not None and str(legacy_backend).strip().lower() == "fastsam":
        base_tracker = legacy_fastsam_model or default_fastsam_model
    elif legacy_fastsam_model is not None:
        base_tracker = legacy_fastsam_model
    else:
        base_tracker = config.get("base_tracker", default_fastsam_model)

    base_tracker = str(base_tracker).strip()
    tracker_lower = base_tracker.lower()
    if "dinov3" in tracker_lower:
        segmentation_backend = "dinov3"
        dinov3_tracking_model_name = base_tracker
        fastsam_model = legacy_fastsam_model or config.get("fastsam_model", default_fastsam_model)
    elif tracker_lower.startswith("fastsam") or tracker_lower.endswith(".pt"):
        segmentation_backend = "fastsam"
        fastsam_model = base_tracker
        dinov3_tracking_model_name = legacy_dinov3_model or default_dinov3_model
    else:
        raise ValueError(
            "base_tracker must be a FastSAM checkpoint such as FastSAM-x.pt "
            "or a DINOv3 model name such as vit_small_patch16_dinov3"
        )

    config["base_tracker"] = base_tracker
    config["segmentation_backend"] = segmentation_backend
    config["fastsam_model"] = fastsam_model
    config["dinov3_tracking_model_name"] = dinov3_tracking_model_name
    tracker.pop("segmentation_backend", None)
    tracker.pop("dinov3_tracking_model_name", None)
    return config


def normalize_tracking_config(root_dir, loaded_config):
    """Fill defaults and normalize path-like config values."""
    defaults = {
        "source": "output.mp4",
        "base_tracker": "FastSAM-s.pt",
        "output": {
            "enabled": True,
            "dir": "outputs",
            "name": "tracked_mask.mp4",
        },
        "tracker": {
            "dinov3_tracking_topk": 5,
            "dinov3_tracking_temperature": 0.2,
            "dinov3_tracking_neighborhood_size": 12,
            "dinov3_tracking_mask_threshold": 0.5,
            "dinov3_tracking_context_frames": 2,
            "image_size": 2048,
            "init_image_size": 2048,
            "bbox_margin": 0.2,
            "max_missed_seconds": 3.0,
            "pose_change_tolerance": "medium",
            "reid_model_name": "efficientnet_b0",
            "reid_component_weights": {
                "appearance": 0.95,
                "color": 0.05,
            },
            "reid_threshold": 0.5,
            "recovery_reid_threshold": 0.6,
            "reid_update_rate": 0.1,
            "reid_memory_size": 20,
            "global_recovery_min_stale": 2,
            "global_motion_gate": 2.5,
            "global_recovery_stride": 2,
            "temporal_memory_update_interval": 18,
            "temporal_memory_min_continuity": 0.45,
            "temporal_memory_min_bbox_iou": 0.50,
            "temporal_memory_min_mask_iou": 0.35,
            "temporal_memory_min_area_ratio": 0.70,
            "temporal_memory_max_area_ratio": 1.35,
            "temporal_memory_core_erode_ratio": 0.04,
            "temporal_memory_min_core_area_ratio": 0.35,
            "global_recovery_motion_relax_medium": 0.02,
            "global_recovery_motion_relax_high": 0.05,
            "global_recovery_overlap_relax": 0.03,
            "global_recovery_min_anchor_similarity": 0.48,
            "global_recovery_min_support_score": 0.2,
            "global_recovery_max_identity_gap": 0.12,
            "global_recovery_max_identity_gap_high_motion": 0.08,
        },
        "runtime": {
            "fast": False,
            "disable_reid": False,
            "disable_clip": False,
            "debug_tracking": False,
            "draw_masks": True,
            "draw_bboxes": True,
            "debug_log_dir": "debug_logs",
            "live_drop_stale_frames": True,
            "live_max_grab_frames": 4,
        },
        "local_tracking": {
            "track_confidence": 0.1,
            "init_match": {
                "mask_weight": 0.75,
                "bbox_weight": 0.25,
            },
            "bbox_init": {
                "area_penalty_weight": 0.12,
            },
            "point_init": {
                "target_area_ratio": 0.12,
                "tiny_area_cutoff": 0.01,
                "tiny_area_penalty": 0.4,
                "large_area_cutoff": 0.6,
                "large_area_penalty": 0.6,
                "aspect_ratio_cutoff": 3.2,
                "aspect_penalty_weight": 0.08,
                "order_penalty_weight": 0.01,
            },
            "continuity": {
                "bbox_weight": 0.45,
                "mask_weight": 0.45,
                "motion_weight": 0.10,
                "high_motion_threshold": 0.6,
                "high_motion_area_ratio_min": 0.6,
                "high_motion_area_ratio_max": 1.7,
                "high_motion_area_penalty": 0.18,
                "area_ratio_min": 0.55,
                "area_ratio_max": 1.9,
                "area_penalty": 0.12,
            },
            "simple_local": {
                "strong_bbox_iou": 0.85,
                "strong_mask_iou": 0.55,
                "strong_max_area_ratio": 1.8,
                "strong_max_motion_ratio": 1.1,
                "area_ratio_reject_1": 1.9,
                "area_ratio_reject_1_mask_iou": 0.55,
                "area_ratio_reject_2": 2.4,
                "area_ratio_reject_2_bbox_iou": 0.85,
                "motion_ratio_reject": 1.3,
                "motion_reject_bbox_iou": 0.55,
                "motion_reject_mask_iou": 0.35,
            },
            "threshold_adjustments": {
                "spatial_base": 0.32,
                "spatial_overlap_bbox_1": 0.25,
                "spatial_overlap_mask_1": 0.2,
                "spatial_value_1": 0.24,
                "spatial_overlap_bbox_2": 0.4,
                "spatial_overlap_mask_2": 0.3,
                "spatial_value_2": 0.16,
                "spatial_area_ratio_min_1": 0.5,
                "spatial_area_ratio_max_1": 2.5,
                "spatial_area_penalty_1": 0.12,
                "spatial_area_ratio_min_2": 0.7,
                "spatial_area_ratio_max_2": 1.5,
                "spatial_area_penalty_2": 0.06,
                "spatial_motion_penalty_high": 0.18,
                "spatial_motion_threshold_mid": 0.8,
                "spatial_motion_penalty_mid": 0.1,
                "spatial_low_overlap_bbox_1": 0.05,
                "spatial_low_overlap_mask_1": 0.04,
                "spatial_low_overlap_penalty_1": 0.12,
                "spatial_low_overlap_bbox_2": 0.1,
                "spatial_low_overlap_mask_2": 0.08,
                "spatial_low_overlap_penalty_2": 0.08,
                "trusted_continuity_threshold": 1.0,
                "overlap_reduce_1": 0.08,
                "overlap_floor_1": 0.35,
                "trusted_continuity_reduce": 0.14,
                "trusted_continuity_floor": 0.3,
                "anchor_high_reduce": 0.05,
                "anchor_high_floor": 0.4,
                "anchor_pair_reduce": 0.08,
                "anchor_pair_floor": 0.36,
                "anchor_similarity_high": 0.75,
                "anchor_similarity_pair": 0.7,
                "live_similarity_pair": 0.62,
                "identity_floor_low": 0.56,
                "identity_floor_mid": 0.64,
                "identity_floor_penalty_low": 0.12,
                "identity_floor_penalty_mid": 0.06,
                "strong_continuity_bbox_iou": 0.55,
                "strong_continuity_mask_iou": 0.45,
                "very_strong_continuity_bbox_iou": 0.72,
                "very_strong_continuity_mask_iou": 0.6,
                "component_floor_low": 0.12,
                "component_penalty_low": 0.1,
                "identity_gap_high": 0.18,
                "identity_gap_mid": 0.1,
                "identity_gap_penalty_high": 0.1,
                "identity_gap_penalty_mid": 0.05,
                "near_distance_scale": 0.35,
                "near_distance_reduce": 0.05,
                "near_distance_floor": 0.38,
                "high_overlap_bbox_iou": 0.3,
                "high_overlap_reduce": 0.1,
                "high_overlap_floor": 0.34,
                "low_res_overlap_bbox_iou": 0.35,
                "low_res_overlap_mask_iou": 0.2,
                "low_res_penalty_high": 0.1,
                "low_res_overlap_bbox_iou_mid": 0.5,
                "low_res_overlap_mask_iou_mid": 0.35,
                "low_res_penalty_mid": 0.05,
                "small_target_frame_ratio": 0.015,
                "small_target_overlap_bbox": 0.08,
                "small_target_overlap_mask": 0.04,
                "small_target_motion_ratio": 1.1,
                "small_target_threshold_relief": 0.08,
                "small_target_threshold_floor": 0.42,
                "small_target_low_res_penalty_scale": 0.35,
                "motion_penalty_high": 0.24,
                "motion_penalty_vhigh_threshold": 0.9,
                "motion_penalty_vhigh": 0.16,
                "motion_penalty_high_threshold": 0.6,
                "motion_penalty_high_mid": 0.12,
                "motion_penalty_mid_threshold": 0.4,
                "motion_penalty_mid": 0.06,
                "low_overlap_bbox_iou_1": 0.05,
                "low_overlap_mask_iou_1": 0.04,
                "low_overlap_penalty_1": 0.12,
                "low_overlap_bbox_iou_2": 0.1,
                "low_overlap_mask_iou_2": 0.08,
                "low_overlap_penalty_2": 0.08,
                "strong_overlap_bbox_iou": 0.45,
                "strong_overlap_mask_iou": 0.35,
                "strong_overlap_reduce": 0.1,
                "strong_overlap_floor": 0.34,
            },
        },
        "recovery": {
            "global_acceptance": {
                "spatial_bbox_iou_min": 0.15,
                "spatial_mask_iou_min": 0.1,
                "spatial_area_ratio_min": 0.5,
                "spatial_area_ratio_max": 2.0,
                "low_res_threshold_boost": 0.08,
                "absolute_min_score": 0.42,
                "small_target_frame_ratio": 0.015,
                "small_target_threshold_relief": 0.06,
                "small_target_motion_relax": 0.04,
                "small_target_support_relief": 0.04,
                "motion_relax_high_threshold": 0.6,
                "motion_relax_medium_threshold": 0.4,
                "overlap_relax_bbox_iou": 0.4,
                "overlap_relax_mask_iou": 0.3,
                "high_motion_identity_gap_threshold": 0.4,
                "support_base": 0.28,
                "support_motion_relax_scale": 0.25,
                "anchor_score_offset": 0.01,
            },
        },
        "scoring": {
            "candidate": {
                "warmup_live_base": 0.22,
                "warmup_live_gain": 0.13,
                "warmup_anchor_base": 0.43,
                "warmup_anchor_decay": 0.08,
                "warmup_memory_base": 0.35,
                "warmup_memory_decay": 0.05,
                "identity_floor_bonus": 0.22,
                "identity_gap_penalty": 0.12,
                "memory_appearance_bonus": 0.08,
                "color_floor_bonus": 0.06,
                "local_anchor_bonus_anchor": 0.72,
                "local_anchor_bonus_live": 0.62,
                "local_anchor_bonus": 0.08,
                "local_color_floor_low": 0.1,
                "local_color_penalty_low": 0.08,
                "local_component_floor_low": 0.12,
                "local_component_penalty_low": 0.18,
                "local_identity_floor_low": 0.48,
                "local_identity_floor_mid": 0.58,
                "local_identity_floor_penalty_low": 0.22,
                "local_identity_floor_penalty_mid": 0.1,
                "local_identity_gap_high": 0.18,
                "local_identity_gap_mid": 0.1,
                "local_identity_gap_penalty_high": 0.12,
                "local_identity_gap_penalty_mid": 0.05,
                "trusted_bbox_iou": 0.42,
                "trusted_mask_iou": 0.24,
                "trusted_motion_ratio": 0.8,
                "trusted_area_ratio_min": 0.4,
                "trusted_area_ratio_max": 2.4,
            },
            "spatial_only": {
                "baseline_score": 0.5,
                "base_score": 0.3,
                "bbox_iou_weight": 0.35,
                "mask_iou_weight": 0.25,
                "distance_penalty_weight": 0.002,
                "area_ratio_min_1": 0.5,
                "area_ratio_max_1": 2.5,
                "area_penalty_1": 0.15,
                "area_ratio_min_2": 0.7,
                "area_ratio_max_2": 1.5,
                "area_penalty_2": 0.08,
            },
            "reference_update": {
                "global_rate_scale": 0.45,
                "anchor_rate_scale": 0.35,
                "score_floor": 0.55,
                "score_mid_bonus": 0.05,
                "score_mid_floor": 0.65,
                "score_confidence_low": 0.55,
                "score_confidence_mid": 0.8,
                "identity_floor_low": 0.5,
                "identity_floor_mid": 0.62,
                "identity_confidence_low": 0.55,
                "identity_confidence_mid": 0.8,
                "identity_gap_high": 0.18,
                "identity_gap_mid": 0.1,
                "identity_gap_confidence_high": 0.6,
                "identity_gap_confidence_mid": 0.82,
                "max_rate": 0.35,
                "max_anchor_rate": 0.12,
                "memory_score_min": 0.55,
                "memory_identity_floor_min": 0.5,
                "memory_identity_gap_max": 0.18,
            },
        },
        "loading": {
            "fastsam_shared": "startup",
            "fastsam_tracking": "startup",
            "dinov3_tracking": "startup",
            "reid_appearance": "startup",
            "clip": "startup",
            "blip_caption": "startup",
            "blip_itm": "startup",
        },
        "prompt": {
            "point": None,
            "bbox": None,
            "text_prompt": None,
        },
        "speech": {
            "hold_key": "l",
            "ambient_duration": 0.2,
        },
    }
    config = _merge_dicts(defaults, loaded_config)
    if config["runtime"].get("fast"):
        config = apply_fast_preset(config)
    config["tracker"].pop("identity_preset", None)

    config = _normalize_base_tracker(config, loaded_config)

    valid_pose_tolerances = {"low", "medium", "high"}
    pose_tolerance = str(config["tracker"].get("pose_change_tolerance", "medium")).strip().lower()
    if pose_tolerance not in valid_pose_tolerances:
        raise ValueError(f"tracker.pose_change_tolerance must be one of: {sorted(valid_pose_tolerances)}")
    config["tracker"]["pose_change_tolerance"] = pose_tolerance

    valid_loading_modes = {"startup", "lazy"}
    for key, value in config["loading"].items():
        normalized_value = str(value).strip().lower()
        if normalized_value not in valid_loading_modes:
            raise ValueError(f"loading.{key} must be one of: {sorted(valid_loading_modes)}")
        config["loading"][key] = normalized_value

    root_dir = Path(root_dir).resolve()
    config["source"] = config.get("source")
    output_dir = Path(config["output"]["dir"]).expanduser()
    if not output_dir.is_absolute():
        output_dir = (root_dir / output_dir).resolve()
    config["output"]["dir"] = str(output_dir)

    debug_log_dir = Path(config["runtime"]["debug_log_dir"]).expanduser()
    if not debug_log_dir.is_absolute():
        debug_log_dir = output_dir / debug_log_dir
    config["runtime"]["debug_log_dir"] = str(debug_log_dir.resolve())
    return config

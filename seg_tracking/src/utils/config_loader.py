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
    tracker["local_top_k"] = min(int(tracker.get("local_top_k", 5)), 3)
    tracker["global_top_k"] = min(int(tracker.get("global_top_k", 15)), 2)
    tracker["global_recovery_stride"] = max(int(tracker.get("global_recovery_stride", 2)), 3)
    tracker["global_recovery_min_stale"] = max(int(tracker.get("global_recovery_min_stale", 2)), 3)
    tracker["global_confirm_frames"] = max(int(tracker.get("global_confirm_frames", 2)), 3)
    tracker["global_confirm_iou"] = max(float(tracker.get("global_confirm_iou", 0.2)), 0.3)
    tracker["global_motion_gate"] = min(float(tracker.get("global_motion_gate", 2.5)), 1.8)
    return updated


def _set_nested_min(config, path, value):
    """Raise one nested numeric value to at least `value`."""
    node = config
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = max(float(node[path[-1]]), float(value))


def _set_nested_max(config, path, value):
    """Lower one nested numeric value to at most `value`."""
    node = config
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = min(float(node[path[-1]]), float(value))


def apply_identity_preset(config):
    """Apply a higher-level identity strictness preset."""
    updated = deepcopy(config)
    preset = str(updated.get("tracker", {}).get("identity_preset", "strict")).strip().lower()
    if preset in {"custom", "manual", "off", "none"}:
        return updated
    if preset not in {"balanced", "strict", "very_strict"}:
        raise ValueError("tracker.identity_preset must be one of: balanced, strict, very_strict, custom")
    if preset == "balanced":
        return updated

    strictness = {
        "strict": {
            "mins": {
                ("tracker", "reid_threshold"): 0.82,
                ("tracker", "recovery_reid_threshold"): 0.78,
                ("tracker", "global_confirm_frames"): 3,
                ("tracker", "global_confirm_iou"): 0.28,
                ("tracker", "local_switch_min_score_margin"): 0.28,
                ("tracker", "local_switch_score_boost"): 0.07,
                ("tracker", "local_switch_threshold_boost"): 0.12,
                ("tracker", "local_switch_no_continuity_score_margin"): 0.48,
                ("tracker", "local_switch_min_anchor_similarity"): 0.84,
                ("tracker", "local_switch_min_memory_similarity"): 0.78,
                ("tracker", "local_switch_min_clip_floor"): 0.30,
                ("tracker", "global_recovery_min_anchor_similarity"): 0.58,
                ("tracker", "global_recovery_min_support_score"): 0.28,
                ("local_tracking", "force_recovery", "min_bbox_iou"): 0.24,
                ("local_tracking", "force_recovery", "min_mask_iou"): 0.14,
                ("local_tracking", "threshold_adjustments", "identity_floor_low"): 0.60,
                ("local_tracking", "threshold_adjustments", "identity_floor_mid"): 0.68,
                ("local_tracking", "threshold_adjustments", "identity_floor_penalty_low"): 0.16,
                ("local_tracking", "threshold_adjustments", "clip_floor_low"): 0.24,
                ("local_tracking", "threshold_adjustments", "clip_floor_mid"): 0.34,
                ("local_tracking", "threshold_adjustments", "clip_floor_penalty_low"): 0.22,
                ("local_tracking", "threshold_adjustments", "component_floor_low"): 0.18,
                ("local_tracking", "threshold_adjustments", "component_penalty_low"): 0.14,
                ("local_tracking", "threshold_adjustments", "semantic_similarity_low"): 0.45,
                ("local_tracking", "threshold_adjustments", "semantic_similarity_mid"): 0.55,
                ("local_tracking", "threshold_adjustments", "semantic_penalty_low"): 0.16,
                ("recovery", "global_acceptance", "absolute_min_score"): 0.50,
                ("recovery", "global_acceptance", "clip_floor_min"): 0.18,
                ("recovery", "global_acceptance", "high_motion_clip_floor_min"): 0.08,
                ("recovery", "global_acceptance", "support_base"): 0.36,
                ("recovery", "pending_confirmation", "embedding_match_threshold_floor"): 0.66,
                ("recovery", "pending_confirmation", "strong_reacquire_anchor_floor"): 0.88,
                ("recovery", "pending_confirmation", "strong_reacquire_memory_floor"): 0.82,
                ("recovery", "pending_confirmation", "anchor_match_floor"): 0.80,
                ("scoring", "candidate", "local_identity_floor_low"): 0.56,
                ("scoring", "candidate", "local_identity_floor_mid"): 0.64,
                ("scoring", "candidate", "local_identity_floor_penalty_low"): 0.28,
                ("scoring", "candidate", "local_clip_floor_low"): 0.22,
                ("scoring", "candidate", "local_clip_floor_mid"): 0.32,
                ("scoring", "candidate", "local_clip_floor_penalty_low"): 0.30,
                ("scoring", "reference_update", "memory_score_min"): 0.68,
                ("scoring", "reference_update", "memory_identity_floor_min"): 0.60,
            },
            "maxs": {
                ("tracker", "reid_update_rate"): 0.04,
                ("tracker", "global_motion_gate"): 1.2,
                ("tracker", "global_recovery_motion_relax_medium"): 0.01,
                ("tracker", "global_recovery_motion_relax_high"): 0.02,
                ("tracker", "global_recovery_overlap_relax"): 0.01,
                ("tracker", "local_switch_max_continuity"): 0.30,
                ("tracker", "local_switch_catastrophic_continuity"): 0.16,
                ("tracker", "local_switch_max_identity_gap"): 0.05,
                ("tracker", "global_recovery_max_identity_gap"): 0.08,
                ("tracker", "global_recovery_max_identity_gap_high_motion"): 0.05,
                ("local_tracking", "continuity", "area_ratio_max"): 1.7,
                ("local_tracking", "continuity", "high_motion_area_ratio_max"): 1.5,
                ("local_tracking", "simple_local", "strong_max_area_ratio"): 1.5,
                ("local_tracking", "simple_local", "strong_max_motion_ratio"): 0.9,
                ("local_tracking", "force_recovery", "motion_threshold_1"): 0.52,
                ("local_tracking", "force_recovery", "motion_threshold_2"): 0.65,
                ("local_tracking", "force_recovery", "motion_threshold_3"): 0.42,
                ("local_tracking", "force_recovery", "motion_threshold_4"): 0.72,
                ("local_tracking", "threshold_adjustments", "identity_gap_high"): 0.12,
                ("local_tracking", "threshold_adjustments", "identity_gap_mid"): 0.06,
                ("recovery", "global_acceptance", "spatial_area_ratio_max"): 1.7,
                ("recovery", "global_acceptance", "anchor_score_offset"): 0.0,
                ("recovery", "pending_confirmation", "embedding_match_threshold_offset"): 0.04,
                ("recovery", "pending_confirmation", "strong_reacquire_identity_gap_max"): 0.06,
                ("scoring", "reference_update", "max_rate"): 0.22,
                ("scoring", "reference_update", "max_anchor_rate"): 0.08,
                ("scoring", "reference_update", "memory_identity_gap_max"): 0.10,
            },
        },
        "very_strict": {
            "mins": {
                ("tracker", "reid_threshold"): 0.86,
                ("tracker", "recovery_reid_threshold"): 0.82,
                ("tracker", "global_confirm_frames"): 4,
                ("tracker", "global_confirm_iou"): 0.32,
                ("tracker", "local_switch_min_score_margin"): 0.34,
                ("tracker", "local_switch_score_boost"): 0.10,
                ("tracker", "local_switch_threshold_boost"): 0.16,
                ("tracker", "local_switch_no_continuity_score_margin"): 0.58,
                ("tracker", "local_switch_min_anchor_similarity"): 0.88,
                ("tracker", "local_switch_min_memory_similarity"): 0.82,
                ("tracker", "local_switch_min_clip_floor"): 0.34,
                ("tracker", "global_recovery_min_anchor_similarity"): 0.64,
                ("tracker", "global_recovery_min_support_score"): 0.34,
                ("local_tracking", "force_recovery", "min_bbox_iou"): 0.28,
                ("local_tracking", "force_recovery", "min_mask_iou"): 0.18,
                ("recovery", "global_acceptance", "absolute_min_score"): 0.56,
                ("recovery", "global_acceptance", "clip_floor_min"): 0.22,
                ("recovery", "global_acceptance", "support_base"): 0.40,
                ("recovery", "pending_confirmation", "embedding_match_threshold_floor"): 0.72,
                ("recovery", "pending_confirmation", "strong_reacquire_anchor_floor"): 0.90,
                ("recovery", "pending_confirmation", "strong_reacquire_memory_floor"): 0.86,
                ("recovery", "pending_confirmation", "anchor_match_floor"): 0.84,
                ("scoring", "reference_update", "memory_score_min"): 0.74,
                ("scoring", "reference_update", "memory_identity_floor_min"): 0.66,
            },
            "maxs": {
                ("tracker", "reid_update_rate"): 0.03,
                ("tracker", "global_motion_gate"): 1.0,
                ("tracker", "global_recovery_motion_relax_medium"): 0.0,
                ("tracker", "global_recovery_motion_relax_high"): 0.01,
                ("tracker", "global_recovery_overlap_relax"): 0.0,
                ("tracker", "local_switch_max_continuity"): 0.24,
                ("tracker", "local_switch_catastrophic_continuity"): 0.12,
                ("tracker", "local_switch_max_identity_gap"): 0.03,
                ("tracker", "global_recovery_max_identity_gap"): 0.06,
                ("tracker", "global_recovery_max_identity_gap_high_motion"): 0.04,
                ("recovery", "global_acceptance", "spatial_area_ratio_max"): 1.5,
                ("recovery", "pending_confirmation", "embedding_match_threshold_offset"): 0.02,
                ("recovery", "pending_confirmation", "strong_reacquire_identity_gap_max"): 0.04,
                ("scoring", "reference_update", "max_rate"): 0.16,
                ("scoring", "reference_update", "max_anchor_rate"): 0.06,
                ("scoring", "reference_update", "memory_identity_gap_max"): 0.08,
            },
        },
    }

    for path, value in strictness[preset]["mins"].items():
        _set_nested_min(updated, path, value)
    for path, value in strictness[preset]["maxs"].items():
        _set_nested_max(updated, path, value)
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
            "optical_flow": {
                "enabled": True,
                "tracking_only": False,
                "resize_width": 320,
                "min_mask_pixels": 48,
                "min_confidence": 0.45,
                "max_points": 900,
                "grid_step": 6,
                "min_tracked_points": 24,
                "max_lk_error": 18.0,
                "forward_backward_max_error": 1.5,
                "interior_erode_ratio": 0.03,
                "transform_model": "homography",
                "homography_min_points": 16,
                "homography_min_inlier_ratio": 0.45,
                "min_area_ratio": 0.25,
                "max_area_ratio": 1.35,
                "max_bbox_area_ratio": 1.5,
                "kalman_enabled": True,
                "kalman_process_noise": 0.03,
                "kalman_measurement_noise": 0.2,
                "segmentation_check_interval": 15,
                "refresh_on_low_confidence": False,
                "refresh_confidence_threshold": 0.6,
                "refresh_cooldown_frames": 10,
                "refresh_on_scale_change": True,
                "scale_change_min_ratio": 0.55,
                "scale_change_max_ratio": 1.8,
                "refresh_on_trusted_overlap_drop": True,
                "trusted_overlap_min_mask_iou": 0.02,
                "trusted_overlap_min_bbox_iou": 0.05,
                "segmentation_check_min_mask_iou": 0.25,
                "segmentation_check_min_bbox_iou": 0.35,
                "segmentation_check_min_trusted_mask_iou": 0.06,
                "segmentation_check_min_trusted_bbox_iou": 0.12,
                "segmentation_check_large_candidate_frame_ratio": 0.55,
                "segmentation_check_large_candidate_min_trusted_coverage": 0.35,
                "segmentation_check_search_proposed_bbox": False,
                "reset_on_rejected_segmentation_refresh": True,
                "forced_refresh_min_trusted_coverage": 0.55,
                "forced_refresh_min_trusted_mask_iou": 0.12,
                "forced_refresh_min_trusted_bbox_iou": 0.22,
            },
            "image_size": 2048,
            "init_image_size": 2048,
            "bbox_margin": 0.2,
            "max_missed_seconds": 3.0,
            "identity_preset": "strict",
            "pose_change_tolerance": "medium",
            "reid_model_name": "efficientnet_b0",
            "reid_threshold": 0.5,
            "recovery_reid_threshold": 0.6,
            "reid_update_rate": 0.1,
            "reid_memory_size": 20,
            "global_recovery_min_stale": 2,
            "global_motion_gate": 2.5,
            "global_confirm_frames": 2,
            "global_confirm_iou": 0.2,
            "local_top_k": 5,
            "global_top_k": 15,
            "global_recovery_stride": 2,
            "local_switch_min_score_margin": 0.2,
            "local_switch_max_continuity": 0.42,
            "local_switch_catastrophic_continuity": 0.14,
            "local_switch_score_boost": 0.04,
            "local_switch_threshold_boost": 0.08,
            "local_switch_no_continuity_score_margin": 0.55,
            "local_switch_max_identity_gap": 0.08,
            "local_switch_min_anchor_similarity": 0.78,
            "local_switch_min_memory_similarity": 0.72,
            "local_switch_min_clip_floor": 0.24,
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
            "video_backend": "opencv",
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
            "prefilter": {
                "point_bonus": 0.24,
                "bbox_overlap_weight": 0.62,
                "mask_overlap_weight": 0.5,
                "distance_penalty_weight": 0.0008,
                "area_penalty_weight": 0.08,
                "fragment_bonus_max_area_ratio": 1.15,
                "fragment_bonus": 0.12,
                "fragment_large_area_penalty_weight": 0.14,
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
                "point_outside_penalty": 0.15,
            },
            "simple_local": {
                "strong_bbox_iou": 0.85,
                "strong_mask_iou": 0.55,
                "strong_max_area_ratio": 1.8,
                "strong_max_motion_ratio": 1.1,
                "point_outside_reject_bbox_iou": 0.7,
                "point_outside_reject_mask_iou": 0.5,
                "area_ratio_reject_1": 1.9,
                "area_ratio_reject_1_mask_iou": 0.55,
                "area_ratio_reject_2": 2.4,
                "area_ratio_reject_2_bbox_iou": 0.85,
                "motion_ratio_reject": 1.3,
                "motion_reject_bbox_iou": 0.55,
                "motion_reject_mask_iou": 0.35,
            },
            "force_recovery": {
                "min_bbox_iou": 0.18,
                "min_mask_iou": 0.1,
                "motion_threshold_1": 0.6,
                "motion_bbox_iou_1": 0.5,
                "motion_mask_iou_1": 0.35,
                "motion_threshold_2": 0.75,
                "motion_bbox_iou_2": 0.65,
                "motion_mask_iou_2": 0.45,
                "motion_threshold_3": 0.5,
                "motion_bbox_iou_3": 0.28,
                "motion_mask_iou_3": 0.16,
                "large_area_ratio": 1.85,
                "large_area_mask_iou": 0.35,
                "small_area_ratio": 0.4,
                "small_area_bbox_iou": 0.4,
                "small_area_mask_iou": 0.25,
                "motion_threshold_4": 0.8,
                "motion_bbox_iou_4": 0.35,
                "motion_mask_iou_4": 0.22,
                "point_outside_bbox_iou": 0.7,
                "point_outside_mask_iou": 0.45,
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
                "clip_floor_low": 0.2,
                "clip_floor_mid": 0.3,
                "clip_floor_penalty_low": 0.16,
                "clip_floor_penalty_mid": 0.08,
                "strong_continuity_bbox_iou": 0.55,
                "strong_continuity_mask_iou": 0.45,
                "very_strong_continuity_bbox_iou": 0.72,
                "very_strong_continuity_mask_iou": 0.6,
                "motion_clip_low": 0.2,
                "motion_clip_mid": 0.28,
                "motion_clip_threshold": 0.6,
                "motion_clip_penalty_low": 0.4,
                "motion_clip_penalty_mid": 0.24,
                "clip_penalty_low": 0.3,
                "clip_penalty_mid": 0.18,
                "clip_similarity_low": 0.16,
                "clip_similarity_mid": 0.24,
                "component_floor_low": 0.12,
                "component_penalty_low": 0.1,
                "identity_gap_high": 0.18,
                "identity_gap_mid": 0.1,
                "identity_gap_penalty_high": 0.1,
                "identity_gap_penalty_mid": 0.05,
                "semantic_similarity_low": 0.4,
                "semantic_similarity_mid": 0.5,
                "semantic_penalty_low": 0.12,
                "semantic_penalty_mid": 0.05,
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
            "plausibility": {
                "max_frame_ratio": 0.72,
                "max_frame_width_ratio": 0.82,
                "max_frame_height_ratio": 0.82,
                "frame_overlap_bbox_iou": 0.35,
                "frame_overlap_mask_iou": 0.25,
                "max_initial_ratio": 3.0,
                "initial_overlap_bbox_iou": 0.35,
                "initial_overlap_mask_iou": 0.2,
                "max_recent_ratio": 1.9,
                "recent_overlap_bbox_iou": 0.3,
                "recent_overlap_mask_iou": 0.18,
                "extreme_motion_scale": 1.7,
                "extreme_motion_min": 2.0,
                "extreme_motion_bbox_iou": 0.18,
                "extreme_motion_mask_iou": 0.12,
                "point_outside_bbox_iou": 0.65,
                "point_outside_mask_iou": 0.5,
                "strong_bbox_iou": 0.9,
                "strong_mask_iou": 0.55,
                "strong_recent_ratio": 1.7,
                "strong_initial_ratio": 2.1,
                "strong_motion_ratio": 1.15,
                "trusted_bbox_iou": 0.42,
                "trusted_mask_iou": 0.24,
                "trusted_recent_ratio": 1.6,
                "trusted_initial_ratio": 2.1,
                "trusted_motion_ratio": 0.8,
                "very_strong_continuity_bbox_iou": 0.72,
                "very_strong_continuity_mask_iou": 0.6,
                "strong_continuity_bbox_iou": 0.55,
                "strong_continuity_mask_iou": 0.45,
                "clip_similarity_reject_low": 0.1,
                "clip_similarity_reject_mid": 0.18,
                "clip_reject_bbox_iou_low": 0.85,
                "clip_reject_mask_iou_low": 0.72,
                "clip_reject_bbox_iou_mid": 0.72,
                "clip_reject_mask_iou_mid": 0.58,
                "semantic_similarity_reject": 0.34,
                "semantic_reject_bbox_iou": 0.55,
                "semantic_reject_mask_iou": 0.4,
                "anchor_similarity_reject": 0.52,
                "identity_floor_reject": 0.5,
                "anchor_reject_bbox_iou": 0.5,
                "anchor_reject_mask_iou": 0.35,
                "clip_floor_reject": 0.16,
            },
            "global_acceptance": {
                "spatial_bbox_iou_min": 0.15,
                "spatial_mask_iou_min": 0.1,
                "spatial_area_ratio_min": 0.5,
                "spatial_area_ratio_max": 2.0,
                "low_res_threshold_boost": 0.08,
                "absolute_min_score": 0.42,
                "clip_floor_min": 0.1,
                "high_motion_clip_floor_min": 0.02,
                "small_target_frame_ratio": 0.015,
                "small_target_threshold_relief": 0.06,
                "small_target_motion_relax": 0.04,
                "small_target_support_relief": 0.04,
                "small_target_clip_floor_relief": 0.08,
                "motion_relax_high_threshold": 0.6,
                "motion_relax_medium_threshold": 0.4,
                "overlap_relax_bbox_iou": 0.4,
                "overlap_relax_mask_iou": 0.3,
                "high_motion_identity_gap_threshold": 0.4,
                "high_motion_clip_threshold": 0.6,
                "support_base": 0.28,
                "support_motion_relax_scale": 0.25,
                "anchor_score_offset": 0.01,
            },
            "pending_confirmation": {
                "bbox_match_floor": 0.18,
                "mask_match_floor": 0.1,
                "embedding_match_threshold_floor": 0.58,
                "embedding_match_threshold_offset": 0.08,
                "strong_reacquire_anchor_offset": 0.12,
                "strong_reacquire_anchor_floor": 0.82,
                "strong_reacquire_memory_offset": 0.08,
                "strong_reacquire_memory_floor": 0.76,
                "strong_reacquire_identity_gap_max": 0.1,
                "anchor_match_floor": 0.72,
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
                "semantic_memory_bonus": 0.18,
                "semantic_memory_best_weight": 0.65,
                "semantic_memory_mean_weight": 0.35,
                "identity_floor_bonus": 0.22,
                "identity_gap_penalty": 0.12,
                "clip_floor_bonus": 0.10,
                "memory_clip_bonus": 0.12,
                "memory_appearance_bonus": 0.08,
                "semantic_memory_clip_bonus": 0.10,
                "color_floor_bonus": 0.06,
                "local_anchor_bonus_anchor": 0.72,
                "local_anchor_bonus_live": 0.62,
                "local_anchor_bonus": 0.08,
                "local_clip_floor_penalty_low": 0.24,
                "local_clip_floor_penalty_mid": 0.12,
                "local_clip_floor_low": 0.18,
                "local_clip_floor_mid": 0.3,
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
                "trusted_point_inside": 1.0,
                "trusted_bbox_iou": 0.42,
                "trusted_mask_iou": 0.24,
                "trusted_motion_ratio": 0.8,
                "trusted_area_ratio_min": 0.4,
                "trusted_area_ratio_max": 2.4,
            },
            "semantic_rerank": {
                "rerank_count": 4,
                "bonus_weight": 0.22,
                "low_cutoff": 0.4,
                "mid_cutoff": 0.5,
                "low_penalty": 0.16,
                "mid_penalty": 0.08,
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
                "clip_floor_low": 0.16,
                "clip_floor_mid": 0.24,
                "clip_confidence_low": 0.5,
                "clip_confidence_mid": 0.8,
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
            "listen_timeout": 5.0,
            "phrase_time_limit": 5.0,
        },
    }
    config = _merge_dicts(defaults, loaded_config)
    if config["runtime"].get("fast"):
        config = apply_fast_preset(config)
    config = apply_identity_preset(config)

    config = _normalize_base_tracker(config, loaded_config)

    valid_pose_tolerances = {"low", "medium", "high"}
    pose_tolerance = str(config["tracker"].get("pose_change_tolerance", "medium")).strip().lower()
    if pose_tolerance not in valid_pose_tolerances:
        raise ValueError(f"tracker.pose_change_tolerance must be one of: {sorted(valid_pose_tolerances)}")
    config["tracker"]["pose_change_tolerance"] = pose_tolerance

    valid_video_backends = {"opencv", "gstreamer", "auto"}
    video_backend = str(config["runtime"].get("video_backend", "opencv")).strip().lower()
    if video_backend not in valid_video_backends:
        raise ValueError(f"runtime.video_backend must be one of: {sorted(valid_video_backends)}")
    config["runtime"]["video_backend"] = video_backend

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

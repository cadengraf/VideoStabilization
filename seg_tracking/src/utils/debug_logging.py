"""Structured debug-log helpers for tracking sessions."""

import json


def build_tracking_debug_record(source, frame_index, recovery_mode, missed_frames, reid_score, display_fps, tracked_bbox, debug_info):
    """Build one structured per-frame debug record for offline inspection."""
    decision = dict(debug_info.get("decision") or {})
    if tracked_bbox is not None:
        tracked_bbox = [int(v) for v in tracked_bbox]
    threshold = decision.get("local_threshold")
    if threshold is not None:
        decision["local_threshold"] = round(float(threshold), 4)
    local_score = decision.get("local_score")
    if local_score is not None:
        decision["local_score"] = round(float(local_score), 4)

    return {
        "event": "frame",
        "source": str(source),
        "frame_index": int(frame_index),
        "recovery_mode": recovery_mode,
        "missed_frames": int(missed_frames),
        "reid_score": None if reid_score is None else round(float(reid_score), 4),
        "display_fps": None if display_fps is None else round(float(display_fps), 3),
        "tracked_bbox": tracked_bbox,
        "decision": decision,
        "local_candidates": debug_info.get("local") or [],
        "global_candidates": debug_info.get("global") or [],
        "runtime_status": debug_info.get("runtime_status"),
        "initial_embedding": debug_info.get("initial_embedding"),
    }


def write_debug_record(debug_log_handle, payload):
    """Append one JSON record to the tracking debug log."""
    if debug_log_handle is None:
        return
    debug_log_handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    debug_log_handle.flush()

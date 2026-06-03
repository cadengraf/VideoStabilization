"""Rendering helpers for drawing masks, boxes, and tracker status text."""

import cv2

from utils.draw_mask import draw_mask_on_image


def render_tracking_frame(
    frame,
    mask,
    bbox,
    frame_index,
    missed_frames,
    reid_score=None,
    recovery_mode="local",
    fps=None,
    draw_mask=True,
    draw_bbox=True,
):
    """Render one preview frame with the current mask, box, and tracker diagnostics."""
    is_stale = missed_frames > 0
    mask_color = (0, 165, 255) if is_stale else (0, 255, 0)
    box_color = (0, 165, 255) if is_stale else ((255, 255, 0) if recovery_mode == "global" else (0, 255, 255))
    rendered = frame.copy()
    if draw_mask:
        rendered = draw_mask_on_image(rendered, mask, color=mask_color)
    if draw_bbox and bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(rendered, (x1, y1), (x2, y2), box_color, 2)
    label = f"Frame {frame_index}"
    if missed_frames > 0:
        label += f" Lost {missed_frames}"
    else:
        label += f" {recovery_mode}"
    if reid_score is not None:
        label += f" ReID {reid_score:.2f}"
    if fps is not None:
        label += f" FPS {fps:.1f}"
    cv2.putText(rendered, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, box_color, 2)
    return rendered

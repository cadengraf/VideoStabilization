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
        score_name = "Flow" if str(recovery_mode).startswith("optical-flow") else "ReID"
        label += f" {score_name} {reid_score:.2f}"
    _draw_text_badge(rendered, label, (16, 16), box_color)
    if fps is not None:
        _draw_text_badge(rendered, f"FPS {fps:.1f}", (16, 56), (255, 255, 255))
    return rendered


def _draw_text_badge(image, text, origin, color):
    """Draw one readable overlay label with a dark backing rectangle."""
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    padding = 6
    top_left = (x, y)
    bottom_right = (x + text_width + (2 * padding), y + text_height + baseline + (2 * padding))
    overlay = image.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, image, 0.45, 0, image)
    cv2.putText(
        image,
        text,
        (x + padding, y + padding + text_height),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

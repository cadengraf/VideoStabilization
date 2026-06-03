"""Shared mask and bounding-box geometry helpers used across project packages."""

import numpy as np


def mask_iou(mask_a, mask_b):
    """Compute IoU between two binary-like masks."""
    a = mask_a if mask_a.dtype == np.bool_ else mask_a > 0
    b = mask_b if mask_b.dtype == np.bool_ else mask_b > 0
    intersection = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


def mask_to_bbox(mask):
    """Convert a binary-like mask into an `[x1, y1, x2, y2]` box."""
    binary = mask if mask.dtype == np.bool_ else mask > 0
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    if not rows.any() or not cols.any():
        return None
    ys = np.flatnonzero(rows)
    xs = np.flatnonzero(cols)
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]


def bbox_area(bbox):
    """Return the area of an axis-aligned bounding box."""
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def bbox_center(bbox):
    """Return the center point of an axis-aligned bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def center_distance(box_a, box_b):
    """Measure Euclidean distance between the centers of two boxes."""
    ax, ay = bbox_center(box_a)
    bx, by = bbox_center(box_b)
    return float(np.hypot(ax - bx, ay - by))


def bbox_iou(box_a, box_b):
    """Compute IoU between two axis-aligned bounding boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def clamp_bbox(bbox, frame_shape):
    """Clamp a box so it remains valid inside the current frame."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return [x1, y1, x2, y2]


def expand_bbox(bbox, frame_shape, margin_ratio):
    """Expand a box by a ratio and clamp it back to the frame bounds."""
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    margin_x = max(4, int(round(width * margin_ratio)))
    margin_y = max(4, int(round(height * margin_ratio)))
    expanded = [x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y]
    return clamp_bbox(expanded, frame_shape)

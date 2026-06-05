"""Shared image and masked-crop helpers used across project packages."""

from PIL import Image

import cv2
import numpy as np

from utils.mask_geometry import mask_to_bbox


def ensure_bgr_uint8(image):
    """Return a contiguous uint8 BGR image suitable for OpenCV-based code paths."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def bgr_to_rgb_uint8(image):
    """Convert one BGR OpenCV image into contiguous uint8 RGB pixels."""
    bgr_image = ensure_bgr_uint8(image)
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb_image)


def extract_mask_crop(frame, mask, bbox=None):
    """Extract one bbox-aligned crop and its binary crop mask from a frame/mask pair."""
    if bbox is None:
        bbox = mask_to_bbox(mask)
        if bbox is None:
            return None, None, None

    x1, y1, x2, y2 = bbox
    crop = frame[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2] > 0
    if crop.size == 0 or not np.any(crop_mask):
        return None, None, None
    return crop, crop_mask, bbox


def masked_crop_to_pil(frame, mask, bbox=None, background_fill=255):
    """Build one masked PIL crop, keeping foreground pixels and replacing the background."""
    crop, crop_mask, resolved_bbox = extract_mask_crop(frame, mask, bbox=bbox)
    if crop is None:
        return None, None
    crop[~crop_mask] = background_fill
    return Image.fromarray(bgr_to_rgb_uint8(crop)), resolved_bbox

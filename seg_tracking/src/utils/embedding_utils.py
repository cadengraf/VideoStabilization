"""Shared embedding-prep helpers used by appearance backbone services."""

from PIL import Image

import numpy as np
import torch

from utils.image_utils import bgr_to_rgb_uint8, extract_mask_crop
from utils.mask_geometry import mask_to_bbox


def normalize_vector(vector):
    """Normalize an embedding vector while tolerating all-zero inputs."""
    norm = torch.linalg.vector_norm(vector)
    if float(norm) <= 1e-8:
        return vector
    return vector / norm


def build_masked_square_crop(frame, mask):
    """Build a square masked PIL crop plus raw crop data for auxiliary features."""
    bbox = mask_to_bbox(mask)
    if bbox is None:
        return None, None, None

    crop_data = extract_mask_crop(frame, mask, bbox=bbox)
    crop, crop_mask = crop_data[:2]
    if crop is None:
        return None, None, None

    crop[~crop_mask] = 0
    height, width = crop.shape[:2]
    side = max(height, width)
    canvas = np.zeros((side, side, 3), dtype=crop.dtype)
    y_offset = (side - height) // 2
    x_offset = (side - width) // 2
    canvas[y_offset : y_offset + height, x_offset : x_offset + width] = crop

    rgb_image = bgr_to_rgb_uint8(canvas)
    pil_image = Image.fromarray(rgb_image)
    return pil_image, crop, crop_mask


def build_masked_square_pil_image(frame, mask):
    """Build a square masked crop as a PIL image."""
    return build_masked_square_crop(frame, mask)[0]

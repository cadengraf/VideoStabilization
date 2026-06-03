import numpy as np
import cv2


def extract_masks(results):
    """Normalize Ultralytics FastSAM output into a numpy mask array."""
    if isinstance(results, list):
        if not results:
            return []
        results = results[0]

    if results.masks is None:
        return []

    return results.masks.data.cpu().numpy()


def draw_mask_on_image(image, mask, color=(0, 255, 0), alpha=0.5):
    """
    Draws a mask on an image with a specified color and transparency.

    Parameters:
    - image: The original image (numpy array).
    - mask: The binary mask to be drawn (numpy array).
    - color: The color to use for the mask (tuple of BGR values).
    - alpha: The transparency level of the mask (float between 0 and 1).

    Returns:
    - The image with the mask drawn on it.
    """
    image_height, image_width = image.shape[:2]
    mask_height, mask_width = mask.shape[:2]

    if (mask_height, mask_width) != (image_height, image_width):
        mask = cv2.resize(mask.astype(np.uint8), (image_width, image_height), interpolation=cv2.INTER_NEAREST)

    # Ensure the mask is binary after any resize operation.
    binary_mask = mask > 0

    blended_image = image.copy()
    if np.any(binary_mask):
        image_pixels = image[binary_mask]
        color_pixels = np.empty_like(image_pixels)
        color_pixels[:] = color
        blended_image[binary_mask] = cv2.addWeighted(image_pixels, 1 - alpha, color_pixels, alpha, 0)

    return blended_image


def mask_to_uint8_image(mask):
    """Convert a binary-ish mask into a writable 8-bit image."""
    return (mask > 0).astype(np.uint8) * 255


def save_mask_outputs(image, mask, mask_path, overlay_path, color=(0, 255, 0), alpha=0.5):
    """Write a raw mask image and a mask overlay image to disk."""
    cv2.imwrite(str(mask_path), mask_to_uint8_image(mask))
    cv2.imwrite(str(overlay_path), draw_mask_on_image(image, mask, color=color, alpha=alpha))

"""Optional one-frame temporal fill for exposed stabilization borders."""

from __future__ import annotations

import cv2
import numpy as np

from .transform_geometry import as_homogeneous


class TemporalBorderFiller:
    """Reuse only pixels that came from the preceding source frame."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.previous_frame: np.ndarray | None = None
        self.previous_warp: np.ndarray | None = None
        self.previous_valid: np.ndarray | None = None

    def fill(
        self,
        rendered: np.ndarray,
        source_shape: tuple[int, int],
        warp: np.ndarray,
        step: np.ndarray,
        *,
        feather_pixels: int = 0,
    ) -> tuple[np.ndarray, float]:
        height, width = source_shape
        source_mask = np.full((height, width), 255, dtype=np.uint8)
        current_valid = cv2.warpAffine(
            source_mask,
            warp[:2].astype(np.float32),
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        output = rendered.copy()
        filled_ratio = 0.0
        if self.previous_frame is not None and self.previous_warp is not None:
            relative = (
                as_homogeneous(warp)
                @ as_homogeneous(step)
                @ np.linalg.inv(self.previous_warp)
            )
            matrix = relative[:2].astype(np.float32)
            previous = cv2.warpAffine(
                self.previous_frame,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            previous_valid = cv2.warpAffine(
                self.previous_valid,
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            usable = (current_valid == 0) & (previous_valid > 0)
            filled_ratio = float(np.mean(usable))
            output[usable] = previous[usable]
            if feather_pixels > 0 and np.any(usable):
                available = (previous_valid > 0) & (current_valid > 0)
                distance = cv2.distanceTransform(current_valid, cv2.DIST_L2, 3)
                blend = np.clip(distance / feather_pixels, 0.0, 1.0)
                edge = available & (blend < 1.0)
                if np.any(edge):
                    alpha = blend[edge][:, None] if output.ndim == 3 else blend[edge]
                    mixed = alpha * output[edge] + (1.0 - alpha) * previous[edge]
                    output[edge] = np.clip(mixed, 0, 255).astype(output.dtype)
        self.previous_frame = output.copy()
        self.previous_warp = as_homogeneous(warp).copy()
        self.previous_valid = current_valid
        return output, filled_ratio

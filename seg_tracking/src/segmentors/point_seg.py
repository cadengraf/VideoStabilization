from segmentors.base import FastSAMSegmentor
from utils.mask_geometry import bbox_area, mask_to_bbox


class PointSegmentation(FastSAMSegmentor):
    """FastSAM point-prompt wrapper that returns the best single mask."""

    def segment_candidates(self, image, selected_point):
        """Return point-prompt masks sorted from best full-instance guess to worst."""
        masks = self._extract_masks(
            image,
            points=[selected_point],
            labels=[1],
        )
        if len(masks) == 0:
            return []

        height, width = image.shape[:2]
        frame_area = float(height * width)
        x, y = int(selected_point[0]), int(selected_point[1])
        ranked = []

        for index, mask in enumerate(masks):
            if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]):
                continue
            if mask[y, x] <= 0:
                continue

            bbox = mask_to_bbox(mask)
            if bbox is None:
                continue

            area = float(bbox_area(bbox))
            area_ratio = area / max(frame_area, 1.0)
            # Point-prompt FastSAM often returns tiny part masks first. Bias toward
            # fuller instances while still rejecting scene-sized masks.
            if area_ratio <= 0.0:
                continue
            if area_ratio > 0.55:
                size_score = -1.0
            elif area_ratio < 0.01:
                size_score = -0.5
            else:
                target_area = 0.12
                size_score = -abs(area_ratio - target_area)

            ranked.append((size_score, area_ratio, -index, mask))

        if not ranked:
            return []

        ranked.sort(reverse=True)
        return [mask for _score, _ratio, _index, mask in ranked]

    def segment(self, image, selected_point):
        """Return the best point-prompt mask for the selected point."""
        masks = self.segment_candidates(image, selected_point)
        if len(masks) == 0:
            return None
        return masks[0]

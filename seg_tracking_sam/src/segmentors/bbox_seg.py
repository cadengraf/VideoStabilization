from segmentors.base import FastSAMSegmentor


class BBoxSegmentation(FastSAMSegmentor):
    """FastSAM bounding-box prompt wrapper."""

    def segment(self, image, bbox):
        # FastSAM expects prompt coordinates against the full image.
        return self._extract_masks(
            image,
            bboxes=bbox,
        )

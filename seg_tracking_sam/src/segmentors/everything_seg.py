from segmentors.base import FastSAMSegmentor


class EverythingSegmentation(FastSAMSegmentor):
    """FastSAM full-frame segmentation wrapper."""

    def segment(self, image):
        return self._extract_masks(image)

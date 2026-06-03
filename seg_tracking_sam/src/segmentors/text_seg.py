from segmentors.base import FastSAMSegmentor


class TextSegmentation(FastSAMSegmentor):
    """FastSAM text-prompt wrapper."""

    def segment(self, image, text_prompt):
        return self._extract_masks(
            image,
            texts=[text_prompt],
            labels=[1],
        )

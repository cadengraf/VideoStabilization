"""Shared FastSAM wrapper utilities for prompt-based segmentors."""

from pathlib import Path

from ultralytics import FastSAM

from utils.draw_mask import extract_masks

_FASTSAM_MODEL_CACHE = {}


def get_shared_fastsam_model(model_path):
    """Return one shared FastSAM model instance for a checkpoint path in this process."""
    resolved_path = str(Path(model_path).expanduser().resolve())
    model = _FASTSAM_MODEL_CACHE.get(resolved_path)
    if model is None:
        model = FastSAM(model_path)
        _FASTSAM_MODEL_CACHE[resolved_path] = model
    return model


class FastSAMSegmentor:
    """Small shared wrapper for running FastSAM with explicit prompt arguments."""

    def __init__(self, model_path="FastSAM-s.pt", image_size=None, model=None, use_shared_model=True, load_mode="startup"):
        self.model_path = model_path
        self.use_shared_model = bool(use_shared_model)
        self.load_mode = str(load_mode).lower()
        self.model = model
        self.image_size = image_size
        if self.model is None and self.load_mode == "startup":
            self.preload()

    def preload(self):
        """Load the configured FastSAM model instance now."""
        if self.model is None:
            if self.use_shared_model:
                self.model = get_shared_fastsam_model(self.model_path)
            else:
                self.model = FastSAM(self.model_path)
        return self.model

    def _ensure_model(self):
        """Return the configured FastSAM model, loading it on first use when needed."""
        return self.preload()

    def _run_model(self, image, **prompt_kwargs):
        """Run FastSAM on the original image array with the configured image size."""
        return self._ensure_model()(
            image,
            imgsz=self.image_size if self.image_size is not None else (image.shape[0], image.shape[1]),
            rect=False,
            retina_masks=True,
            verbose=False,
            **prompt_kwargs,
        )

    def _run_track_model(self, image, persist=False, **track_kwargs):
        """Run Ultralytics FastSAM tracking exactly through the built-in track API."""
        return self._ensure_model().track(
            image,
            persist=persist,
            imgsz=self.image_size if self.image_size is not None else (image.shape[0], image.shape[1]),
            rect=False,
            retina_masks=True,
            verbose=False,
            tracker=track_kwargs.pop("tracker", "bytetrack.yaml"),
            **track_kwargs,
        )

    def _run_track_source(self, source, stream=True, persist=False, **track_kwargs):
        """Run Ultralytics FastSAM tracking directly on the original source."""
        return self._ensure_model().track(
            source=source,
            stream=stream,
            persist=persist,
            imgsz=self.image_size,
            rect=False,
            retina_masks=True,
            verbose=False,
            tracker=track_kwargs.pop("tracker", "bytetrack.yaml"),
            **track_kwargs,
        )

    def _extract_masks(self, image, **prompt_kwargs):
        """Run FastSAM and normalize the returned masks into numpy arrays."""
        return extract_masks(self._run_model(image, **prompt_kwargs))

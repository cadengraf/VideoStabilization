"""Project-local CLIP loading helpers."""

import torch
from transformers import CLIPModel, CLIPProcessor


def _normalize(vector):
    """Normalize an embedding vector while tolerating all-zero inputs."""
    norm = torch.linalg.vector_norm(vector)
    if float(norm) <= 1e-8:
        return vector
    return vector / norm


def _coerce_feature_vector(output, preferred_attr):
    """Extract one 1D feature vector from either a tensor or a model output object."""
    if isinstance(output, torch.Tensor):
        tensor = output
    else:
        tensor = getattr(output, preferred_attr, None)
        if tensor is None:
            tensor = getattr(output, "pooler_output", None)
        if tensor is None:
            tensor = getattr(output, "last_hidden_state", None)
            if tensor is not None and tensor.ndim >= 2:
                tensor = tensor[:, 0]
        if tensor is None:
            raise TypeError(f"Unsupported CLIP output type: {type(output).__name__}")

    if tensor.ndim == 0:
        return tensor.reshape(1).detach().cpu()
    if tensor.ndim == 1:
        return tensor.detach().cpu()
    return tensor[0].detach().cpu()


class ClipService:
    """Configurable CLIP loader used by tracking and ReID code."""

    _processor_cache = {}
    _model_cache = {}

    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cpu", load_mode="startup"):
        self.model_name = model_name
        self.device = device
        self.load_mode = str(load_mode).lower()
        self._processor = None
        self._model = None
        self._last_error = None
        if self.load_mode == "startup":
            self.load()

    @property
    def loaded(self):
        """Return True when the CLIP model stack is loaded."""
        return self._model is not None and self._processor is not None

    @property
    def last_error(self):
        """Return the most recent CLIP load failure, if any."""
        return self._last_error

    def load(self):
        """Load CLIP lazily and keep the most recent error for debugging."""
        try:
            if self._processor is None:
                self._processor = self._processor_cache.get(self.model_name)
                if self._processor is None:
                    self._processor = CLIPProcessor.from_pretrained(self.model_name)
                    self._processor_cache[self.model_name] = self._processor
            if self._model is None:
                model_key = (self.model_name, self.device)
                self._model = self._model_cache.get(model_key)
                if self._model is None:
                    self._model = CLIPModel.from_pretrained(self.model_name)
                    self._model.to(self.device)
                    self._model.eval()
                    self._model_cache[model_key] = self._model
                else:
                    self._model.to(self.device)
                    self._model.eval()
            self._last_error = None
            return True
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._processor = None
            self._model = None
            return False

    def encode_image(self, image):
        """Encode one PIL image with CLIP."""
        if not self.load():
            return None
        with torch.inference_mode():
            inputs = self._processor(images=image, return_tensors="pt").to(self.device)
            image_output = self._model.get_image_features(**inputs)
            image_features = _coerce_feature_vector(image_output, preferred_attr="image_embeds")
        return _normalize(image_features)

    def encode_text(self, text):
        """Encode one text prompt with CLIP."""
        if not text or not self.load():
            return None
        with torch.inference_mode():
            inputs = self._processor(text=[text], return_tensors="pt", padding=True).to(self.device)
            text_output = self._model.get_text_features(**inputs)
            text_features = _coerce_feature_vector(text_output, preferred_attr="text_embeds")
        return _normalize(text_features)

    def score_image_text(self, image, text):
        """Return 0..1 CLIP similarity between one PIL image and one text prompt."""
        image_embedding = self.encode_image(image)
        text_embedding = self.encode_text(text)
        if image_embedding is None or text_embedding is None:
            return -1.0
        similarity = float(torch.clamp(torch.dot(image_embedding, text_embedding), -1.0, 1.0))
        return max(0.0, min(1.0, 0.5 * (similarity + 1.0)))

    def runtime_status(self):
        """Return one debug-friendly CLIP status snapshot."""
        return {
            "clip_model_name": self.model_name,
            "clip_dependency_available": True,
            "clip_loaded": self.loaded,
            "clip_last_error": self._last_error,
        }

"""Project-local EfficientNet loading helpers."""

import timm
import torch
from timm.data import create_transform, resolve_data_config

from utils.embedding_utils import build_masked_square_pil_image, normalize_vector


class EfficientNetService:
    """Standalone EfficientNet wrapper that can encode object crops on its own."""

    def __init__(self, model_name="efficientnet_b0", device=None, load_mode="startup"):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.load_mode = str(load_mode).lower()
        self.model = None
        self.transform = None
        if self.load_mode == "startup":
            self.preload()

    def preload(self):
        """Load the EfficientNet model and preprocessing transform now."""
        if self.model is None:
            self.model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
            self.model.eval()
            self.model.to(self.device)
            data_config = resolve_data_config({}, model=self.model)
            self.transform = create_transform(**data_config, is_training=False)
        return self.model

    def runtime_status(self):
        """Return one debug-friendly EfficientNet status snapshot."""
        return {
            "device": self.device,
            "efficientnet_model_name": self.model_name,
            "efficientnet_loaded": self.model is not None,
        }

    def encode_image(self, image):
        """Encode one PIL image with EfficientNet."""
        embeddings = self.encode_images([image])
        return None if not embeddings else embeddings[0]

    def encode_images(self, images):
        """Encode a batch of PIL images with EfficientNet."""
        valid_images = [image for image in images if image is not None]
        if not valid_images:
            return None
        self.preload()
        tensor = torch.stack([self.transform(image) for image in valid_images], dim=0).to(self.device)
        with torch.inference_mode():
            embeddings = self.model(tensor)
        return [normalize_vector(embedding.detach().cpu()) for embedding in embeddings]

    def encode_mask(self, frame, mask):
        """Encode one frame/mask pair with EfficientNet only."""
        pil_image = build_masked_square_pil_image(frame, mask)
        if pil_image is None:
            return None
        return self.encode_image(pil_image)

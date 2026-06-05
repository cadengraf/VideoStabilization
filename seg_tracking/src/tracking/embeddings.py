"""Embedding extraction and composition helpers shared by tracking code."""

import cv2
import numpy as np
import torch

from tracking.dinov3 import DINOv3Service
from tracking.efficientnet import EfficientNetService
from tracking.mobileVIT import MobileViTService
from utils.embedding_utils import build_masked_square_crop, normalize_vector


def encode_mask_color(crop, crop_mask):
    """Build a compact masked color descriptor to complement deep embeddings."""
    if crop.size == 0 or not np.any(crop_mask):
        return None

    mask_u8 = crop_mask.astype(np.uint8) * 255
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    hist_h = cv2.calcHist([hsv], [0], mask_u8, [8], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], mask_u8, [4], [0, 256]).flatten()
    hist_v = cv2.calcHist([hsv], [2], mask_u8, [4], [0, 256]).flatten()
    color_hist = np.concatenate([hist_h, hist_s, hist_v]).astype(np.float32)
    hist_total = float(color_hist.sum())
    if hist_total > 1e-6:
        color_hist /= hist_total

    masked_pixels = crop[crop_mask]
    if masked_pixels.size == 0:
        return torch.from_numpy(color_hist)

    mean_bgr = masked_pixels.mean(axis=0).astype(np.float32) / 255.0
    std_bgr = masked_pixels.std(axis=0).astype(np.float32) / 255.0
    fill_ratio = np.array(
        [float(np.count_nonzero(crop_mask)) / max(1.0, float(crop_mask.size))],
        dtype=np.float32,
    )
    color_features = np.concatenate([color_hist, mean_bgr, std_bgr, fill_ratio]).astype(np.float32)
    return normalize_vector(torch.from_numpy(color_features))


def build_mask_embedding(frame, mask, appearance_service=None, clip_service=None):
    """Turn a segmented mask into combined appearance/CLIP/color components."""
    pil_image, crop, crop_mask = build_masked_square_crop(frame, mask)
    if pil_image is None:
        return None

    appearance_embedding = None if appearance_service is None else appearance_service.encode_image(pil_image)
    clip_embedding = None if clip_service is None else clip_service.encode_image(pil_image)
    color_embedding = encode_mask_color(crop, crop_mask)
    return {
        "appearance": appearance_embedding,
        "clip": clip_embedding,
        "color": color_embedding,
    }


def build_mask_embeddings(frame, masks, appearance_service=None, clip_service=None):
    """Batch-encode segmented masks into combined embedding structures."""
    prepared = []
    for mask in masks:
        pil_image, crop, crop_mask = build_masked_square_crop(frame, mask)
        if pil_image is None:
            prepared.append(None)
        else:
            prepared.append((pil_image, crop, crop_mask))

    valid_images = [item[0] for item in prepared if item is not None]
    if not valid_images or appearance_service is None:
        return [None for _item in prepared]

    encode_images = getattr(appearance_service, "encode_images", None)
    appearance_embeddings = (
        encode_images(valid_images)
        if callable(encode_images)
        else [appearance_service.encode_image(image) for image in valid_images]
    )
    if appearance_embeddings is None:
        appearance_embeddings = []

    clip_embeddings = []
    if clip_service is not None:
        clip_embeddings = [clip_service.encode_image(image) for image in valid_images]

    embeddings = []
    embedding_index = 0
    for item in prepared:
        if item is None:
            embeddings.append(None)
            continue
        _pil_image, crop, crop_mask = item
        appearance_embedding = (
            appearance_embeddings[embedding_index] if embedding_index < len(appearance_embeddings) else None
        )
        clip_embedding = clip_embeddings[embedding_index] if embedding_index < len(clip_embeddings) else None
        embedding_index += 1
        embeddings.append(
            {
                "appearance": appearance_embedding,
                "clip": clip_embedding,
                "color": encode_mask_color(crop, crop_mask),
            }
        )
    return embeddings


def compare_combined_embeddings(embedding_a, embedding_b):
    """Compare component embeddings separately instead of one merged cosine score."""
    if embedding_a is None or embedding_b is None:
        return {
            "overall": 0.0,
            "appearance": 0.0,
            "clip": 0.0,
            "color": 0.0,
        }

    components = {}
    weighted_scores = []
    total_weight = 0.0

    component_specs = (
        ("appearance", 0.24),
        ("clip", 0.56),
        ("color", 0.14),
    )
    for key, weight in component_specs:
        value_a = embedding_a.get(key)
        value_b = embedding_b.get(key)
        if value_a is None or value_b is None:
            components[key] = 0.0
            continue
        score = float(torch.clamp(torch.dot(value_a, value_b), -1.0, 1.0))
        components[key] = score
        weighted_scores.append(weight * score)
        total_weight += weight

    overall = sum(weighted_scores) / max(total_weight, 1e-8)
    clip_score = components.get("clip", 0.0)
    appearance_score = components.get("appearance", 0.0)
    clip_present = embedding_a.get("clip") is not None and embedding_b.get("clip") is not None
    if clip_present:
        if clip_score <= 0.08:
            overall = min(overall, clip_score + 0.10)
        elif clip_score <= 0.16:
            overall = min(overall, (0.6 * clip_score) + (0.4 * appearance_score))
        elif clip_score <= 0.26:
            overall = min(overall, (0.72 * clip_score) + (0.28 * appearance_score))
    components["overall"] = overall
    return components


def combined_similarity(embedding_a, embedding_b):
    """Compute cosine-like similarity for one combined embedding pair."""
    if embedding_a is None or embedding_b is None:
        return 0.0
    return compare_combined_embeddings(embedding_a, embedding_b)["overall"]


def update_combined_reference(reference_embedding, candidate_embedding, update_rate):
    """Blend a new embedding into the running combined reference."""
    if candidate_embedding is None:
        return reference_embedding
    if reference_embedding is None:
        return candidate_embedding
    alpha = min(max(float(update_rate), 0.0), 1.0)

    blended = {}
    for key in ("appearance", "clip", "color"):
        reference_value = reference_embedding.get(key)
        candidate_value = candidate_embedding.get(key)
        if reference_value is None:
            blended[key] = candidate_value
        elif candidate_value is None:
            blended[key] = reference_value
        else:
            blended[key] = normalize_vector(((1.0 - alpha) * reference_value) + (alpha * candidate_value))
    return blended


class CombinedEmbeddingService:
    """Compose standalone model services into the tracker's combined embedding API."""

    def __init__(
        self,
        model_name="efficientnet_b0",
        update_rate=0.1,
        clip_model_name="openai/clip-vit-base-patch32",
        device=None,
        clip_service=None,
        enable_clip_image=False,
        appearance_load_mode="startup",
        clip_load_mode="startup",
    ):
        self.update_rate = float(update_rate)
        self.enable_clip_image = bool(enable_clip_image)
        self.appearance_load_mode = str(appearance_load_mode).lower()
        self.clip_load_mode = str(clip_load_mode).lower()
        self.clip_model_name = clip_model_name
        self.appearance = self._build_appearance_service(
            model_name=model_name,
            device=device,
            load_mode=self.appearance_load_mode,
        )
        self.clip = clip_service

    def _build_appearance_service(self, model_name, device=None, load_mode="startup"):
        """Construct the configured appearance backbone service."""
        lowered_name = str(model_name).lower()
        if "dinov3" in lowered_name:
            return DINOv3Service(model_name=model_name, device=device, load_mode=load_mode)
        if "mobilevit" in lowered_name:
            return MobileViTService(model_name=model_name, device=device, load_mode=load_mode)
        if "efficientnet" in lowered_name:
            return EfficientNetService(model_name=model_name, device=device, load_mode=load_mode)
        raise ValueError(
            f"Unsupported reid_model_name '{model_name}'. Use an EfficientNet name like "
            f"'efficientnet_b0', a MobileViT name like 'mobilevitv2_150', "
            f"or a Meta DINOv3 name like 'vit_small_patch16_dinov3'."
        )

    def _get_clip_service(self):
        """Create CLIP only when text or CLIP-image scoring is actually requested."""
        if self.clip is None:
            from tracking.clip import ClipService

            self.clip = ClipService(
                model_name=self.clip_model_name,
                device=self.appearance.device,
                load_mode=self.clip_load_mode,
            )
        return self.clip

    @property
    def device(self):
        """Expose the active device for callers that need it for debugging."""
        return self.appearance.device

    def encode_image(self, image):
        """Encode one PIL image with the configured appearance backbone only."""
        return self.appearance.encode_image(image)

    def encode_mask(self, frame, mask):
        """Encode one segmented mask into the combined embedding structure."""
        return build_mask_embedding(
            frame,
            mask,
            appearance_service=self.appearance,
            clip_service=self._get_clip_service() if self.enable_clip_image else None,
        )

    def encode_masks(self, frame, masks):
        """Batch-encode segmented masks into combined embedding structures."""
        return build_mask_embeddings(
            frame,
            masks,
            appearance_service=self.appearance,
            clip_service=self._get_clip_service() if self.enable_clip_image else None,
        )

    def encode_text(self, text):
        """Encode one text prompt through the standalone CLIP service."""
        return self._get_clip_service().encode_text(text)

    def compare_embeddings(self, embedding_a, embedding_b):
        """Compare two combined embeddings component-by-component."""
        return compare_combined_embeddings(embedding_a, embedding_b)

    def similarity(self, embedding_a, embedding_b):
        """Return the overall combined similarity score for two embeddings."""
        return combined_similarity(embedding_a, embedding_b)

    def update_reference(self, reference_embedding, candidate_embedding, update_rate=None):
        """Blend a candidate embedding into the running reference."""
        rate = self.update_rate if update_rate is None else float(update_rate)
        return update_combined_reference(reference_embedding, candidate_embedding, update_rate=rate)

    def runtime_status(self, probe_clip=False):
        """Return one combined debug snapshot for the standalone services."""
        status = {}
        status.update(self.appearance.runtime_status())
        if self.clip is not None:
            status.update(self.clip.runtime_status())
        else:
            status["clip_loaded"] = False
            status["clip_available"] = False
        status["clip_image_enabled"] = self.enable_clip_image
        if probe_clip:
            clip = self._get_clip_service()
            if not clip.loaded:
                clip.load()
            status.update(clip.runtime_status())
            status["clip_image_enabled"] = self.enable_clip_image
        return status

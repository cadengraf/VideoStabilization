"""Helpers for reranking text-prompt masks using CLIP/BLIP semantics."""

from difflib import SequenceMatcher
import re

import numpy as np
import skfuzzy as fuzz
import torch

from tracking.blip import BlipService
from tracking.clip import ClipService
from utils.image_utils import masked_crop_to_pil
from utils.mask_geometry import bbox_area, mask_to_bbox


def _normalize_text(text):
    """Normalize text for fuzzy prompt/caption matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


class CaptionTextPromptRanker:
    """Rank candidate masks by how well CLIP/BLIP semantics match the text prompt."""

    def __init__(
        self,
        model_name="Salesforce/blip-image-captioning-base",
        itm_model_name="Salesforce/blip-itm-base-coco",
        device="cpu",
        clip_model_name="openai/clip-vit-base-patch32",
        max_candidates=3,
        clip_service=None,
        blip_service=None,
        clip_load_mode="startup",
        blip_caption_load_mode="startup",
        blip_itm_load_mode="startup",
    ):
        self.model_name = model_name
        self.itm_model_name = itm_model_name
        self.clip_model_name = clip_model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_candidates = max(1, int(max_candidates))
        self.blip_caption_load_mode = str(blip_caption_load_mode).lower()
        self.blip_itm_load_mode = str(blip_itm_load_mode).lower()
        self.blip = blip_service or BlipService(
            caption_model_name=model_name,
            itm_model_name=itm_model_name,
            device=self.device,
            load_mode="lazy",
        )
        if self.blip_caption_load_mode == "startup":
            self.blip.load_caption()
        if self.blip_itm_load_mode == "startup":
            self.blip.load_itm()
        self.clip = clip_service or ClipService(
            model_name=clip_model_name,
            device=self.device,
            load_mode=clip_load_mode,
        )

    @property
    def available(self):
        """Return True because BLIP is now a required dependency."""
        return True

    @property
    def itm_available(self):
        """Return True because BLIP ITM is now a required dependency."""
        return True

    def rerank_masks(self, frame, masks, prompt, score_all=False, semantic_only=False):
        """Return masks sorted best-first by caption similarity to the text prompt."""
        if masks is None:
            return masks
        if hasattr(masks, "shape"):
            if len(masks) == 0:
                return masks
        elif len(masks) == 0:
            return masks
        normalized_prompt = _normalize_text(prompt)
        if not normalized_prompt:
            return masks

        ranked = []
        if score_all:
            candidate_masks = list(masks)
            skipped_masks = []
        else:
            candidate_masks = masks[: self.max_candidates]
            skipped_masks = masks[self.max_candidates :]
        for index, mask in enumerate(candidate_masks):
            geometry = self._mask_geometry(frame, mask)
            ranked.append(
                (self._score_mask(frame, mask, normalized_prompt, geometry, semantic_only=semantic_only), index, mask)
            )

        ranked.sort(key=lambda item: item[0], reverse=True)
        reranked = [mask for _score, _index, mask in ranked]
        if hasattr(skipped_masks, "tolist"):
            skipped_masks = list(skipped_masks)
        return reranked + list(skipped_masks)

    def describe_mask(self, frame, mask):
        """Generate a BLIP caption for one mask crop when the captioner is available."""
        if not self.available:
            return None
        caption = self._caption_mask(frame, mask)
        return caption if caption else None

    def score_mask(self, frame, mask, prompt):
        """Score one mask directly against a text prompt using BLIP caption similarity."""
        normalized_prompt = _normalize_text(prompt)
        if not normalized_prompt:
            return -1.0
        geometry = self._mask_geometry(frame, mask)
        return self._score_mask(frame, mask, normalized_prompt, geometry=geometry)

    def filter_masks(self, frame, masks, max_candidates=None, preserve_order=False):
        """Drop obviously scene-like masks before caption matching or UI confirmation."""
        if masks is None:
            return masks
        if hasattr(masks, "shape"):
            if len(masks) == 0:
                return masks
        elif len(masks) == 0:
            return masks

        max_candidates = self.max_candidates if max_candidates is None else max(1, int(max_candidates))
        plausible = []
        fallback = []
        for index, mask in enumerate(masks):
            geometry = self._mask_geometry(frame, mask)
            if geometry is None:
                continue
            item = (self._geometry_score(geometry), index, mask)
            if self._is_scene_like(geometry):
                fallback.append(item)
            else:
                plausible.append(item)

        if preserve_order:
            ordered_plausible = [mask for _score, _index, mask in plausible]
            if ordered_plausible:
                return ordered_plausible[:max_candidates]
            ordered_fallback = [mask for _score, _index, mask in fallback]
            return ordered_fallback[:max_candidates]

        ranked = plausible if plausible else fallback
        ranked.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return [mask for _score, _index, mask in ranked[:max_candidates]]

    def filter_scene_like_masks(self, frame, masks):
        """Keep every plausible non-scene candidate without spatial reordering or early caps."""
        if masks is None:
            return masks
        if hasattr(masks, "shape"):
            if len(masks) == 0:
                return masks
        elif len(masks) == 0:
            return masks

        plausible = []
        fallback = []
        for mask in masks:
            geometry = self._mask_geometry(frame, mask)
            if geometry is None:
                continue
            if self._is_scene_like(geometry):
                fallback.append(mask)
            else:
                plausible.append(mask)
        return plausible if plausible else fallback

    def _mask_geometry(self, frame, mask):
        """Measure simple geometry cues used to reject room-sized masks."""
        bbox = mask_to_bbox(mask)
        if bbox is None:
            return None

        height, width = frame.shape[:2]
        frame_area = max(1.0, float(height * width))
        x1, y1, x2, y2 = bbox
        box_width = max(1.0, float(x2 - x1))
        box_height = max(1.0, float(y2 - y1))
        aspect_ratio = max(box_width / box_height, box_height / box_width)
        mask_area_ratio = float(np.count_nonzero(mask > 0)) / frame_area
        bbox_area_ratio = float(bbox_area(bbox)) / frame_area
        border_touches = sum(
            [
                x1 <= 2,
                y1 <= 2,
                x2 >= (width - 2),
                y2 >= (height - 2),
            ]
        )
        return {
            "mask_area_ratio": mask_area_ratio,
            "bbox_area_ratio": bbox_area_ratio,
            "border_touches": border_touches,
            "aspect_ratio": aspect_ratio,
        }

    def _is_scene_like(self, geometry):
        """Detect masks that look more like background/room blobs than one object."""
        if geometry["mask_area_ratio"] >= 0.55:
            return True
        if geometry["bbox_area_ratio"] >= 0.78:
            return True
        if geometry["border_touches"] >= 3:
            return True
        if geometry["border_touches"] >= 2 and geometry["mask_area_ratio"] >= 0.35:
            return True
        return False

    def _geometry_score(self, geometry):
        """Prefer object-scale masks over tiny fragments and giant scene coverage."""
        target_area_ratio = 0.10
        size_score = -abs(geometry["mask_area_ratio"] - target_area_ratio)
        aspect_penalty = max(0.0, geometry["aspect_ratio"] - 3.5) * 0.05
        border_penalty = 0.06 * geometry["border_touches"]
        return size_score - aspect_penalty - border_penalty

    def _score_mask(self, frame, mask, normalized_prompt, geometry=None, semantic_only=False):
        """Caption one mask crop and score how well that caption matches the prompt."""
        if geometry is None:
            geometry = self._mask_geometry(frame, mask)
        bbox = mask_to_bbox(mask)
        if bbox is None or geometry is None:
            return -1.0

        clip_score = self._clip_text_match_score(frame, mask, normalized_prompt, bbox=bbox)
        itm_score = self._image_text_match_score(frame, mask, normalized_prompt, bbox=bbox)
        caption_score = self._caption_match_score(frame, mask, normalized_prompt, bbox=bbox)
        if clip_score < 0.0 and itm_score < 0.0 and caption_score < 0.0:
            return -1.0
        semantic_terms = []
        if clip_score >= 0.0:
            semantic_terms.append((0.62, clip_score))
        if itm_score >= 0.0:
            semantic_terms.append((0.25, itm_score))
        if caption_score >= 0.0:
            semantic_terms.append((0.13, caption_score))
        total_weight = sum(weight for weight, _score in semantic_terms)
        semantic_score = sum(weight * score for weight, score in semantic_terms) / max(total_weight, 1e-6)
        if semantic_only:
            return semantic_score
        return self._fuzzy_mask_score(semantic_score, geometry)

    def _clip_text_match_score(self, frame, mask, normalized_prompt, bbox=None):
        """Score a mask crop against the exact prompt using CLIP similarity."""
        if bbox is None:
            bbox = mask_to_bbox(mask)
        if bbox is None:
            return -1.0

        image = masked_crop_to_pil(frame, mask, bbox=bbox)[0]
        if image is None:
            return -1.0
        return self.clip.score_image_text(image, normalized_prompt)

    def _caption_match_score(self, frame, mask, normalized_prompt, bbox=None):
        """Score a mask by how well its generated caption matches the prompt."""
        if not self.available:
            return -1.0
        caption = self._caption_mask(frame, mask, bbox=bbox)
        if not caption:
            return -1.0
        normalized_caption = _normalize_text(caption)
        if not normalized_caption:
            return -1.0

        ratio = SequenceMatcher(None, normalized_prompt, normalized_caption).ratio()
        prompt_tokens = [token for token in normalized_prompt.split() if token]
        token_hits = 0.0
        if prompt_tokens:
            token_hits = sum(token in normalized_caption for token in prompt_tokens) / float(len(prompt_tokens))
        substring_bonus = (
            1.0 if normalized_prompt in normalized_caption or normalized_caption in normalized_prompt else 0.0
        )
        return (0.55 * ratio) + (0.35 * token_hits) + (0.10 * substring_bonus)

    def _caption_mask(self, frame, mask, bbox=None):
        """Caption a masked crop with BLIP."""
        if not self.available:
            return None
        if bbox is None:
            bbox = mask_to_bbox(mask)
        if bbox is None:
            return None

        image = masked_crop_to_pil(frame, mask, bbox=bbox)[0]
        if image is None:
            return None
        return self.blip.caption(image, max_new_tokens=24)

    def _image_text_match_score(self, frame, mask, normalized_prompt, bbox=None):
        """Score a mask crop against the exact prompt using BLIP image-text matching."""
        if not self.itm_available:
            return -1.0
        if bbox is None:
            bbox = mask_to_bbox(mask)
        if bbox is None:
            return -1.0

        image = masked_crop_to_pil(frame, mask, bbox=bbox)[0]
        if image is None:
            return -1.0
        return self.blip.image_text_match(image, normalized_prompt)

    def _fuzzy_mask_score(self, caption_score, geometry):
        """Blend semantic and geometric cues with fuzzy membership scoring."""
        caption_good = float(fuzz.trimf(np.array([caption_score]), [0.45, 0.8, 1.0])[0])
        caption_ok = float(fuzz.trimf(np.array([caption_score]), [0.2, 0.5, 0.75])[0])
        area_good = float(fuzz.trimf(np.array([geometry["mask_area_ratio"]]), [0.02, 0.12, 0.28])[0])
        area_small = float(fuzz.trapmf(np.array([geometry["mask_area_ratio"]]), [0.0, 0.0, 0.01, 0.04])[0])
        area_large = float(fuzz.trapmf(np.array([geometry["mask_area_ratio"]]), [0.24, 0.4, 1.0, 1.0])[0])
        border_clean = float(fuzz.trapmf(np.array([geometry["border_touches"]]), [0.0, 0.0, 0.5, 1.5])[0])
        border_heavy = float(fuzz.trapmf(np.array([geometry["border_touches"]]), [1.5, 2.5, 4.0, 4.0])[0])
        aspect_good = float(fuzz.trapmf(np.array([geometry["aspect_ratio"]]), [1.0, 1.0, 2.0, 3.2])[0])
        aspect_bad = float(fuzz.trapmf(np.array([geometry["aspect_ratio"]]), [3.0, 4.0, 8.0, 8.0])[0])

        object_likely = max(
            min(caption_good, area_good, border_clean),
            min(caption_good, area_good, aspect_good),
            min(caption_ok, area_good, border_clean, aspect_good),
        )
        scene_likely = max(
            min(area_large, border_heavy),
            min(area_large, aspect_bad),
            min(border_heavy, caption_ok * 0.8),
        )
        fragment_likely = max(
            min(area_small, caption_good),
            min(area_small, aspect_bad),
        )
        return (0.75 * caption_score) + (0.55 * object_likely) - (0.65 * scene_likely) - (0.25 * fragment_likely)

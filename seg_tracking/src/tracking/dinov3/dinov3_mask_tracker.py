"""DINOv3 feature propagation for single-target mask tracking."""

import math

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F


class DINOv3MaskTracker:
    """Propagate one accepted target mask through video frames with DINOv3 patch features."""

    def __init__(
        self,
        model_name="vit_small_patch16_dinov3",
        device=None,
        image_size=None,
        load_mode="startup",
        topk=5,
        temperature=0.2,
        neighborhood_size=12,
        mask_threshold=0.5,
        max_context_frames=2,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.load_mode = str(load_mode).lower()
        self.topk = max(1, int(topk))
        self.temperature = max(float(temperature), 1e-6)
        self.neighborhood_size = max(float(neighborhood_size), 0.0)
        self.mask_threshold = min(max(float(mask_threshold), 0.0), 1.0)
        self.max_context_frames = max(1, int(max_context_frames))
        self.model = None
        self.patch_size = 16
        self._context_features = []
        self._context_probs = []
        self._neighborhood_cache = {}
        self._last_features = None
        self._last_feature_shape = None
        self._reference_area_ratio = None
        if self.load_mode == "startup":
            self.preload()

    def preload(self):
        """Load the DINOv3 model used for frame-level patch correspondence."""
        if self.model is None:
            self.model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
            self.model.eval()
            self.model.to(self.device)
            patch_size = getattr(getattr(self.model, "patch_embed", None), "patch_size", None)
            if isinstance(patch_size, tuple):
                self.patch_size = int(patch_size[0])
            elif patch_size is not None:
                self.patch_size = int(patch_size)
        return self.model

    def runtime_status(self):
        """Return a compact status snapshot for debug logs."""
        return {
            "dinov3_tracking_model_name": self.model_name,
            "dinov3_tracking_loaded": self.model is not None,
            "dinov3_tracking_device": self.device,
            "dinov3_tracking_context_frames": len(self._context_features),
        }

    def reset(self, frame, mask):
        """Seed propagation from the current accepted frame/mask pair."""
        self._context_features = []
        self._context_probs = []
        self._last_features = None
        self._last_feature_shape = None
        self._reference_area_ratio = None
        self.update_reference(frame, mask)

    def update_reference(self, frame, mask):
        """Add one accepted frame/mask pair to the rolling propagation context."""
        if frame is None or mask is None:
            return
        features = self._last_features
        feature_shape = self._last_feature_shape
        if features is None or feature_shape is None:
            features, feature_shape = self._extract_features(frame)
        probs = self._mask_to_probs(mask, feature_shape)
        frame_area = max(1.0, float(mask.shape[0] * mask.shape[1]))
        self._reference_area_ratio = float(np.count_nonzero(mask)) / frame_area
        self._context_features.append(features.detach())
        self._context_probs.append(probs.detach())
        self._context_features = self._context_features[-self.max_context_frames :]
        self._context_probs = self._context_probs[-self.max_context_frames :]

    def track(self, frame):
        """Return one propagated target mask candidate for the next frame."""
        if frame is None or not self._context_features:
            return []
        current_features, feature_shape = self._extract_features(frame)
        self._last_features = current_features
        self._last_feature_shape = feature_shape
        context_features = torch.stack(self._context_features, dim=0)
        context_probs = torch.stack(self._context_probs, dim=0)
        current_probs = self._propagate(current_features, context_features, context_probs)
        foreground = current_probs[..., 1][None, None, :, :]
        upsampled = F.interpolate(
            foreground,
            size=frame.shape[:2],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        prob_map = upsampled.detach().cpu().numpy()
        mask = self._threshold_probability_map(prob_map)
        mask = self._largest_component(mask)
        if not np.any(mask):
            return []
        return [(0, mask)]

    def _extract_features(self, frame):
        """Extract L2-normalized spatial patch features for one BGR frame."""
        self.preload()
        tensor = self._preprocess_frame(frame)
        with torch.inference_mode():
            tokens = self.model.forward_features(tensor)
        prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 0) or 0)
        patch_tokens = tokens[:, prefix_tokens:, :]
        _, _channels, height, width = tensor.shape
        feature_shape = (height // self.patch_size, width // self.patch_size)
        features = patch_tokens.reshape(1, feature_shape[0], feature_shape[1], -1)[0]
        return F.normalize(features, dim=-1, p=2), feature_shape

    def _preprocess_frame(self, frame):
        """Convert a BGR uint8 frame to normalized DINOv3 input with patch-aligned size."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device, dtype=torch.float32)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0) / 255.0
        height, width = tensor.shape[-2:]
        target_height = self._round_up(height, self.patch_size)
        target_width = self._round_up(width, self.patch_size)
        if (target_height, target_width) != (height, width):
            tensor = F.interpolate(tensor, size=(target_height, target_width), mode="bicubic", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        return (tensor - mean) / std

    def _mask_to_probs(self, mask, feature_shape):
        """Downsample a binary mask into background/foreground patch probabilities."""
        mask_tensor = torch.from_numpy(mask.astype(np.float32)).to(self.device)
        mask_tensor = mask_tensor[None, None, :, :]
        foreground = F.interpolate(mask_tensor, size=feature_shape, mode="area")[0, 0]
        foreground = foreground.clamp(0.0, 1.0)
        background = 1.0 - foreground
        return torch.stack((background, foreground), dim=-1)

    def _propagate(self, current_features, context_features, context_probs):
        """Propagate context mask probabilities to current-frame patches."""
        current_h, current_w = current_features.shape[:2]
        _context_t, context_h, context_w, _dim = context_features.shape
        neighborhood_mask = self._make_neighborhood_mask(current_h, current_w, context_h, context_w)
        dot = torch.einsum("ijd,tuvd->ijtuv", current_features, context_features)
        dot = torch.where(neighborhood_mask[:, :, None, :, :], dot, -torch.inf)
        dot = dot.flatten(2, -1).flatten(0, 1)
        topk = min(self.topk, dot.shape[1])
        kth_values = torch.topk(dot, dim=1, k=topk).values
        dot = torch.where(dot >= kth_values[:, -1:], dot, -torch.inf)
        weights = F.softmax(dot / self.temperature, dim=1)
        probs = torch.mm(weights, context_probs.flatten(0, 2))
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return probs.unflatten(0, (current_h, current_w))

    def _make_neighborhood_mask(self, current_h, current_w, context_h, context_w):
        """Build or fetch a local patch-neighborhood mask."""
        key = (current_h, current_w, context_h, context_w, self.device, self.neighborhood_size)
        cached = self._neighborhood_cache.get(key)
        if cached is not None:
            return cached
        current_y = torch.arange(current_h, dtype=torch.float32, device=self.device)
        current_x = torch.arange(current_w, dtype=torch.float32, device=self.device)
        context_y = torch.arange(context_h, dtype=torch.float32, device=self.device)
        context_x = torch.arange(context_w, dtype=torch.float32, device=self.device)
        current_grid = torch.stack(torch.meshgrid(current_y, current_x, indexing="ij"), dim=-1)
        context_grid = torch.stack(torch.meshgrid(context_y, context_x, indexing="ij"), dim=-1)
        distance = torch.linalg.vector_norm(
            current_grid[:, :, None, None, :] - context_grid[None, None, :, :, :],
            ord=2,
            dim=-1,
        )
        mask = distance <= self.neighborhood_size
        self._neighborhood_cache[key] = mask
        return mask

    @staticmethod
    def _largest_component(mask):
        """Keep the largest connected foreground component for a stable target mask."""
        mask_u8 = mask.astype(np.uint8)
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        if num_labels <= 1:
            return mask
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == largest_label

    def _threshold_probability_map(self, prob_map):
        """Convert propagated foreground probabilities to a mask without dropping tiny targets."""
        max_prob = float(np.max(prob_map)) if prob_map.size else 0.0
        threshold = self.mask_threshold
        if self._reference_area_ratio is not None and self._reference_area_ratio <= 0.02:
            threshold = min(threshold, max(0.12, 0.55 * max_prob))
        mask = prob_map >= threshold
        if np.any(mask):
            return mask
        return self._top_probability_mask(prob_map)

    def _top_probability_mask(self, prob_map):
        """Fallback for tiny objects whose propagated probabilities stay below threshold."""
        if prob_map.size == 0:
            return np.zeros_like(prob_map, dtype=bool)
        if float(np.max(prob_map)) <= 1e-6:
            return np.zeros_like(prob_map, dtype=bool)
        reference_ratio = self._reference_area_ratio if self._reference_area_ratio is not None else 0.002
        target_pixels = int(round(reference_ratio * float(prob_map.size)))
        target_pixels = max(4, min(target_pixels, max(4, prob_map.size // 4)))
        flat = prob_map.reshape(-1)
        if target_pixels >= flat.size:
            return np.ones_like(prob_map, dtype=bool)
        cutoff = np.partition(flat, flat.size - target_pixels)[flat.size - target_pixels]
        return prob_map >= cutoff

    @staticmethod
    def _round_up(value, multiple):
        return int(math.ceil(float(value) / float(multiple)) * multiple)

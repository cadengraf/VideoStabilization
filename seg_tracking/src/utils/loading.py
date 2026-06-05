"""Startup preloading helpers for heavyweight runtime components outside the tracker constructor."""

import torch

from tracking.blip import BlipService
from tracking.clip import ClipService


def _device():
    """Return the preferred torch device for heavyweight model startup."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def preload_configured_components(config):
    """Eagerly load configured components that the tracker constructor does not already warm."""
    loading_cfg = config["loading"]
    runtime_cfg = config["runtime"]
    device = _device()

    if loading_cfg["clip"] == "startup" and runtime_cfg["disable_reid"] and not runtime_cfg["disable_clip"]:
        ClipService(model_name="openai/clip-vit-base-patch32", device=device, load_mode="startup")

    if (loading_cfg["blip_caption"] == "startup" or loading_cfg["blip_itm"] == "startup") and not runtime_cfg["disable_clip"]:
        blip = BlipService(device=device, load_mode="lazy")
        if loading_cfg["blip_caption"] == "startup":
            blip.load_caption()
        if loading_cfg["blip_itm"] == "startup":
            blip.load_itm()

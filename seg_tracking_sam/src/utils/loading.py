"""Startup preloading helpers for heavyweight runtime components outside the tracker constructor."""


def preload_configured_components(config):
    """Leave CLIP/BLIP cold unless text-prompt resolution explicitly needs them."""
    _ = config

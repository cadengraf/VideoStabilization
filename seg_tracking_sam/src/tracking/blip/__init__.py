__all__ = ["BlipService"]


def __getattr__(name):
    """Lazy-export the BLIP service without importing transformers on package import."""
    if name == "BlipService":
        from .blip_service import BlipService

        return BlipService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

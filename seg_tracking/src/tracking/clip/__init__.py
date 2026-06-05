__all__ = ["ClipService"]


def __getattr__(name):
    """Lazy-export the CLIP service without importing transformers on package import."""
    if name == "ClipService":
        from .clip_service import ClipService

        return ClipService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

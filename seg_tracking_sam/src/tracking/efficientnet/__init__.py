__all__ = ["EfficientNetService"]


def __getattr__(name):
    """Lazy-export the EfficientNet service without importing timm on package import."""
    if name == "EfficientNetService":
        from .efficientnet_service import EfficientNetService

        return EfficientNetService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

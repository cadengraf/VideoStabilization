__all__ = ["MobileViTService"]


def __getattr__(name):
    """Lazy-export the MobileViT service without forcing helper import cycles."""
    if name == "MobileViTService":
        from .mobilevit_service import MobileViTService

        return MobileViTService
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

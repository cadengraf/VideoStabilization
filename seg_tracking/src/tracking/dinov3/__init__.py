__all__ = ["DINOv3Service"]


def __getattr__(name):
    """Lazy-export the DINOv3 service without importing timm on package import."""
    if name == "DINOv3Service":
        from .dinov3_service import DINOv3Service

        return DINOv3Service
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

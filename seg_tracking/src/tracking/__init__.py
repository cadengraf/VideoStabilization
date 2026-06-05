__all__ = ["VideoMaskTracker"]


def __getattr__(name):
    """Lazy-export the tracker to avoid package import cycles."""
    if name == "VideoMaskTracker":
        from .video_mask_tracker import VideoMaskTracker

        return VideoMaskTracker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

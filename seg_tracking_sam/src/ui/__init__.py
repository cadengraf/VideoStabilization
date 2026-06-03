__all__ = ["render_tracking_frame"]


def __getattr__(name):
    """Lazy-export UI helpers without importing OpenCV windows on package import."""
    if name == "render_tracking_frame":
        from .render import render_tracking_frame

        return render_tracking_frame
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

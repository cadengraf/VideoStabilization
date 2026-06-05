__all__ = ["select_mask_candidate", "select_prompt", "render_tracking_frame"]


def __getattr__(name):
    """Lazy-export UI helpers without importing OpenCV windows on package import."""
    if name in {"select_mask_candidate", "select_prompt"}:
        from .prompt_ui import select_mask_candidate, select_prompt

        return {
            "select_mask_candidate": select_mask_candidate,
            "select_prompt": select_prompt,
        }[name]
    if name == "render_tracking_frame":
        from .render import render_tracking_frame

        return render_tracking_frame
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

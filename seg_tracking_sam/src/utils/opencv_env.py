"""Runtime helpers for making OpenCV's Qt backend behave in local environments."""

import os
from pathlib import Path


def configure_opencv_qt_fonts():
    """Point Qt at a real font directory when the OpenCV wheel ships without one."""
    if os.environ.get("QT_QPA_FONTDIR") and os.environ.get("OPENCV_QT_FONTDIR"):
        return

    candidate_dirs = [
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
        "/usr/share/fonts/truetype/freefont",
    ]
    for candidate in candidate_dirs:
        if Path(candidate).is_dir():
            os.environ.setdefault("QT_QPA_FONTDIR", candidate)
            os.environ.setdefault("OPENCV_QT_FONTDIR", candidate)
            return

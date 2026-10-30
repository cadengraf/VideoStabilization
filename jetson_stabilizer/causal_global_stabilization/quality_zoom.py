"""Optional bounded-rate zoom control for adaptive crop."""

from __future__ import annotations

import numpy as np


def next_zoom(
    previous: float,
    required: float,
    *,
    minimum: float,
    maximum: float,
    hysteresis: float,
    attack_step: float,
    release_rate: float,
) -> float:
    """Move zoom toward demand without visible one-frame jumps."""
    target = float(np.clip(required, minimum, maximum))
    if target > previous + hysteresis:
        updated = min(target, previous + attack_step)
    elif target < previous - hysteresis:
        updated = previous + release_rate * (target - previous)
    else:
        updated = previous
    return float(np.clip(updated, minimum, maximum))

"""Causal correction gate for sustained turns and crop pressure."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..config import TurnGateConfig
from .transform_geometry import centered_params, matrix_from_centered_params


class SelectiveCorrectionGate:
    def __init__(self, config: TurnGateConfig, frame_size: tuple[int, int]):
        self.config = config
        self.frame_size = frame_size
        self.rates: deque[float] = deque(maxlen=config.window)
        self.reset()

    def reset(self) -> None:
        self.rates.clear()
        self.retention = 1.0
        self.turn_speed_dps = 0.0
        self.turn_score = 0.0
        self.crop_pressure = 0.0
        self.crop_score = 0.0

    def update(
        self,
        correction: np.ndarray,
        step: np.ndarray,
        dt: float,
        accepted: bool,
        previous_crop_fraction: float,
    ) -> np.ndarray:
        if not self.config.enabled:
            return correction

        if accepted:
            angle = centered_params(step, self.frame_size)[2]
            self.rates.append(float(np.degrees(angle) / dt))
        else:
            # A missing estimate must not prolong a stale turn decision.
            self.rates.clear()

        self.turn_speed_dps = 0.0
        self.turn_score = 0.0
        if len(self.rates) >= self.config.minimum_samples:
            rates = np.asarray(self.rates, dtype=np.float64)
            absolute_sum = float(np.abs(rates).sum())
            consistency = abs(float(rates.sum())) / max(absolute_sum, 1e-9)
            self.turn_speed_dps = abs(float(rates.mean()))
            if consistency >= self.config.minimum_consistency:
                self.turn_score = float(np.clip(
                    (self.turn_speed_dps - self.config.start_dps)
                    / (self.config.full_dps - self.config.start_dps), 0.0, 1.0,
                ))

        self.crop_pressure = float(np.clip(1.0 - previous_crop_fraction, 0.0, 1.0))
        self.crop_score = float(np.clip(
            (self.crop_pressure - self.config.crop_pressure_start)
            / (self.config.crop_pressure_full - self.config.crop_pressure_start), 0.0, 1.0,
        ))
        target = 1.0 - (1.0 - self.config.minimum_retention) * max(
            self.turn_score, self.crop_score
        )
        delta = target - self.retention
        step_limit = self.config.attack_step if delta < 0 else self.config.release_step
        self.retention += float(np.clip(delta, -step_limit, step_limit))
        if self.retention >= 1.0:
            return correction
        params = centered_params(correction, self.frame_size)
        params *= self.retention
        return matrix_from_centered_params(params, self.frame_size)

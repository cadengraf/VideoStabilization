"""Optional causal intent and velocity prediction helpers."""

from __future__ import annotations

from collections import deque

import numpy as np


class WindowIntent:
    """Detect sustained movement by sign consistency and acceleration."""

    def __init__(self, length: int = 5):
        self.history: deque[np.ndarray] = deque(maxlen=length)

    def reset(self) -> None:
        self.history.clear()

    def update(self, velocity: np.ndarray) -> np.ndarray:
        self.history.append(np.asarray(velocity, dtype=np.float64).copy())
        if len(self.history) < 3:
            return np.zeros_like(velocity, dtype=np.float64)
        samples = np.stack(self.history)
        mean_speed = np.mean(np.abs(samples), axis=0)
        sign_consistency = np.abs(np.mean(samples, axis=0)) / np.maximum(mean_speed, 1e-6)
        acceleration = np.mean(np.abs(np.diff(samples, axis=0)), axis=0)
        steadiness = 1.0 / (1.0 + acceleration / np.maximum(mean_speed, 1e-6))
        return np.clip(sign_consistency * steadiness, 0.0, 1.0)


class AlphaBetaPose:
    """Track a pose and its velocity without using future frames."""

    def __init__(self, alpha: float, beta: float, intent_gain: float = 0.0):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.intent_gain = float(intent_gain)
        self.reset()

    def reset(self) -> None:
        self.pose: np.ndarray | None = None
        self.velocity = np.zeros(4, dtype=np.float64)

    def update(
        self,
        measured_pose: np.ndarray,
        dt: float,
        confidence: float,
        intent: np.ndarray,
    ) -> np.ndarray:
        measurement = np.asarray(measured_pose, dtype=np.float64)
        if self.pose is None:
            self.pose = measurement.copy()
            return self.pose.copy()
        interval = max(float(dt), 1e-4)
        predicted = self.pose + self.velocity * interval
        residual = measurement - predicted
        trust = np.clip(float(confidence), 0.0, 1.0)
        gain = np.clip(self.alpha * trust + self.intent_gain * intent, 0.0, 1.0)
        velocity_gain = np.clip(self.beta * trust * intent, 0.0, 1.0)
        self.pose = predicted + gain * residual
        self.velocity += velocity_gain * residual / interval
        return self.pose.copy()

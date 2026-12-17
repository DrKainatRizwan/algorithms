"""Adaptive conformal inference (Gibbs & Candes, 2021) for online data under shift."""
from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from .split import conformal_quantile


class AdaptiveConformal:
    """Online interval predictor whose working miscoverage level follows
    ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)``.

    A fixed base model produces point forecasts; interval radii come from a sliding
    window of recent absolute residuals evaluated at the adapted level.
    """

    def __init__(self, predict: Callable[[np.ndarray], np.ndarray], alpha: float = 0.1,
                 gamma: float = 0.01, window: int = 200):
        self.predict, self.alpha, self.gamma = predict, alpha, gamma
        self.alpha_t = alpha
        self.scores: deque[float] = deque(maxlen=window)
        self.alpha_history: list[float] = [alpha]

    def warm_start(self, X: np.ndarray, y: np.ndarray) -> None:
        for s in np.abs(y - self.predict(X)):
            self.scores.append(float(s))

    def radius(self) -> float:
        a = self.alpha_t
        if a <= 0:
            return float("inf")
        if a >= 1:
            return 0.0
        return conformal_quantile(np.array(self.scores), a)

    def step(self, x: np.ndarray, y: float) -> tuple[float, float, bool]:
        """Issue an interval for ``x``, then observe ``y`` and update; returns (lo, hi, covered)."""
        mu = float(self.predict(x[None, :])[0])
        r = self.radius()
        err = 0.0 if abs(y - mu) <= r else 1.0
        self.alpha_t += self.gamma * (self.alpha - err)
        self.alpha_history.append(self.alpha_t)
        self.scores.append(abs(y - mu))
        return mu - r, mu + r, err == 0.0

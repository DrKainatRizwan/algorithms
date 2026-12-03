"""Loss functions providing gradients and hessians for Newton boosting."""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


class SquaredLoss:
    """0.5 (f - y)^2 for regression."""

    def init_score(self, y: np.ndarray) -> float:
        return float(np.mean(y))

    def grad_hess(self, y: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return f - y, np.ones_like(f)

    def loss(self, y: np.ndarray, f: np.ndarray) -> float:
        return float(np.mean(0.5 * (f - y) ** 2))


class LogisticLoss:
    """Binary cross-entropy on the log-odds ``f`` with labels in {0, 1}."""

    def init_score(self, y: np.ndarray) -> float:
        p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def grad_hess(self, y: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = sigmoid(f)
        return p - y, np.maximum(p * (1 - p), 1e-6)

    def loss(self, y: np.ndarray, f: np.ndarray) -> float:
        # log(1+e^f) - y f, computed stably.
        return float(np.mean(np.logaddexp(0.0, f) - y * f))

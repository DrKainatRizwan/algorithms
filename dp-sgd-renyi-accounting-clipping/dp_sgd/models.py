"""Binary classifiers exposing vectorised *per-sample* gradients."""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _bce(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


class LogisticModel:
    """Logistic regression with a flat parameter vector ``[w, b]``."""

    def __init__(self, dim: int, seed: int = 0):
        self.dim = dim
        self.params = np.zeros(dim + 1)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(x @ self.params[:-1] + self.params[-1])

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= 0.5).astype(np.int64)

    def losses(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _bce(self.predict_proba(x), y)

    def per_sample_grads(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Gradient matrix of shape (n, n_params)."""
        r = (self.predict_proba(x) - y)[:, None]
        return np.hstack([r * x, r])


class MLPModel:
    """One-hidden-layer tanh network, flat parameters ``[W1, b1, w2, b2]``."""

    def __init__(self, dim: int, hidden: int = 16, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim, self.hidden = dim, hidden
        w1 = rng.normal(scale=1.0 / np.sqrt(dim), size=(dim, hidden))
        w2 = rng.normal(scale=1.0 / np.sqrt(hidden), size=hidden)
        self.params = np.concatenate([w1.ravel(), np.zeros(hidden), w2, [0.0]])

    def _unpack(self):
        d, h = self.dim, self.hidden
        p = self.params
        return p[: d * h].reshape(d, h), p[d * h: d * h + h], p[d * h + h: d * h + 2 * h], p[-1]

    def _forward(self, x: np.ndarray):
        w1, b1, w2, b2 = self._unpack()
        a = np.tanh(x @ w1 + b1)
        return a, _sigmoid(a @ w2 + b2)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._forward(x)[1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x) >= 0.5).astype(np.int64)

    def losses(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return _bce(self.predict_proba(x), y)

    def per_sample_grads(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        _, _, w2, _ = self._unpack()
        a, p = self._forward(x)
        r = (p - y)[:, None]                       # dL/dz2
        da = r * w2[None, :] * (1 - a * a)         # dL/dz1
        g_w1 = x[:, :, None] * da[:, None, :]      # (n, d, h)
        return np.hstack([g_w1.reshape(len(x), -1), da, r * a, r])

    @property
    def n_params(self) -> int:
        return self.params.size

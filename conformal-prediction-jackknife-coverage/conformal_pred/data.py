"""Synthetic data generators."""
from __future__ import annotations

import numpy as np


def hetero_regression(n: int, d: int, rng: np.random.Generator):
    """y = x.w + noise whose scale grows with |x_0|; returns X, y, noise sd."""
    X = rng.normal(size=(n, d))
    w = np.linspace(1.0, -1.0, d)
    sd = 0.2 + 1.2 * np.abs(X[:, 0])
    return X, X @ w + sd * rng.normal(size=n), sd


def gaussian_blobs(n: int, n_classes: int, d: int, rng: np.random.Generator, sep: float = 1.5):
    centres = sep * rng.normal(size=(n_classes, d))
    y = rng.integers(0, n_classes, size=n)
    return centres[y] + rng.normal(size=(n, d)), y


def shifting_stream(T: int, d: int, rng: np.random.Generator, shift_at: int, drift: float = 2.0):
    """Linear stream whose coefficients change at ``shift_at`` and noise doubles."""
    w1 = rng.normal(size=d)
    w2 = w1 + drift * rng.normal(size=d) / np.sqrt(d)
    X = rng.normal(size=(T, d))
    w = np.where(np.arange(T)[:, None] < shift_at, w1, w2)
    noise = np.where(np.arange(T) < shift_at, 0.5, 1.0) * rng.normal(size=T)
    return X, (X * w).sum(axis=1) + noise

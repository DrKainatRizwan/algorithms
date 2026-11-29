"""Synthetic datasets and helpers (seeded, numpy only)."""
from __future__ import annotations

import numpy as np


def make_blobs(n: int, dim: int = 10, sep: float = 1.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two Gaussian classes whose means differ by ``sep`` along a random direction."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    y = rng.integers(0, 2, size=n)
    x = rng.normal(size=(n, dim)) + np.outer(2 * y - 1, direction) * sep / 2
    return x, y.astype(np.int64)


def make_rings(n: int, noise: float = 0.15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two concentric rings in 2-D; not linearly separable."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    r = np.where(y == 0, 1.0, 2.2) + rng.normal(scale=noise, size=n)
    th = rng.uniform(0, 2 * np.pi, size=n)
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=1), y.astype(np.int64)


def train_test_split(x: np.ndarray, y: np.ndarray, test_frac: float = 0.3, seed: int = 0):
    """Shuffled split returning ``x_tr, y_tr, x_te, y_te``."""
    idx = np.random.default_rng(seed).permutation(len(x))
    k = int(len(x) * (1 - test_frac))
    a, b = idx[:k], idx[k:]
    return x[a], y[a], x[b], y[b]


def standardize(x_tr: np.ndarray, *others: np.ndarray):
    """Z-score using training statistics."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-12
    return tuple((a - mu) / sd for a in (x_tr, *others))

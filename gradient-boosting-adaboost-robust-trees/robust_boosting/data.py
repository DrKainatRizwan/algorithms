"""Small seeded synthetic datasets."""

from __future__ import annotations

import numpy as np


def make_moons(n: int = 400, noise: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaving half circles."""
    rng = np.random.default_rng(seed)
    h = n // 2
    t0 = rng.uniform(0, np.pi, h)
    t1 = rng.uniform(0, np.pi, n - h)
    a = np.c_[np.cos(t0), np.sin(t0)]
    b = np.c_[1 - np.cos(t1), 0.5 - np.sin(t1)]
    X = np.vstack([a, b]) + rng.normal(0, noise, (n, 2))
    y = np.r_[np.zeros(h, int), np.ones(n - h, int)]
    p = rng.permutation(n)
    return X[p], y[p]


def make_blobs(n: int = 300, centers: int = 3, std: float = 1.0, seed: int = 0):
    """Gaussian clusters on a circle (multi-class)."""
    rng = np.random.default_rng(seed)
    ang = 2 * np.pi * np.arange(centers) / centers
    mu = 3.0 * np.c_[np.cos(ang), np.sin(ang)]
    y = rng.integers(0, centers, n)
    return mu[y] + rng.normal(0, std, (n, 2)), y


def make_xor(n: int = 400, d: int = 4, noise: float = 0.1, seed: int = 0):
    """XOR of the signs of the first two features plus ``d-2`` nuisance features."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, d))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    flip = rng.random(n) < noise
    return X, np.where(flip, 1 - y, y)


def make_friedman(n: int = 300, noise: float = 0.5, seed: int = 0):
    """Friedman #1 regression benchmark (5 informative + 5 nuisance features)."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, 10))
    y = (
        10 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20 * (X[:, 2] - 0.5) ** 2
        + 10 * X[:, 3]
        + 5 * X[:, 4]
        + rng.normal(0, noise, n)
    )
    return X, y


def train_test_split(X, y, test_fraction: float = 0.3, seed: int = 0):
    """Shuffle and split into train and test parts."""
    p = np.random.default_rng(seed).permutation(len(X))
    k = int(len(X) * (1 - test_fraction))
    return X[p[:k]], X[p[k:]], y[p[:k]], y[p[k:]]

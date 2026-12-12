"""Synthetic datasets and small helpers."""

from __future__ import annotations

import numpy as np


def make_regression_data(n: int, d: int = 5, noise: float = 0.1, seed: int = 0):
    """Smooth nonlinear target: sum of sines plus an interaction term, with noise."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, d))
    f = np.sin(X[:, 0]) + 0.5 * np.cos(2 * X[:, 1 % d]) + 0.3 * X[:, 0] * X[:, (2 % d)]
    y = f + noise * rng.standard_normal(n)
    return X, y, f


def train_test_split(X: np.ndarray, y: np.ndarray, test_frac: float = 0.25, seed: int = 0):
    """Deterministic shuffled split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    k = int(len(X) * (1 - test_frac))
    tr, te = idx[:k], idx[k:]
    return X[tr], X[te], y[tr], y[te]


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

"""Synthetic data generators with controllable contamination."""
from __future__ import annotations

import numpy as np


def make_linear_data(n: int, coef: np.ndarray, intercept: float = 0.0,
                     noise: float = 0.1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian design ``X`` and ``y = X @ coef + intercept + noise``."""
    rng = np.random.default_rng(seed)
    coef = np.asarray(coef, dtype=float)
    X = rng.normal(size=(n, coef.size))
    y = X @ coef + intercept + noise * rng.normal(size=n)
    return X, y


def make_line_data(n: int, slope: float = 2.0, intercept: float = 1.0,
                   noise: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """1-D line with uniform abscissae on [-5, 5]."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-5, 5, n)
    return x, slope * x + intercept + noise * rng.normal(size=n)


def contaminate(X: np.ndarray, y: np.ndarray, fraction: float, seed: int = 0,
                shift: float = 30.0, leverage: bool = False
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replace a ``fraction`` of the rows by gross outliers.

    Vertical outliers get a large response offset; with ``leverage=True`` the
    covariates are also pushed far away (bad leverage points).  Returns the
    corrupted ``(X, y)`` and a boolean mask marking the outliers.
    """
    rng = np.random.default_rng(seed)
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    n = len(y)
    k = int(round(fraction * n))
    mask = np.zeros(n, dtype=bool)
    idx = rng.choice(n, size=k, replace=False)
    mask[idx] = True
    y[idx] += shift * (1 + rng.random(k)) * rng.choice([-1, 1], size=k)
    if leverage:
        X[idx] += 8.0 + 4.0 * rng.random(X[idx].shape)
    return X, y, mask


def make_circle_data(n: int, centre=(1.0, -2.0), radius: float = 3.0, noise: float = 0.05,
                     outlier_fraction: float = 0.3, seed: int = 0
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Noisy circle points plus uniform clutter; returns points and inlier mask."""
    rng = np.random.default_rng(seed)
    n_out = int(round(outlier_fraction * n))
    n_in = n - n_out
    t = rng.uniform(0, 2 * np.pi, n_in)
    pts = np.c_[centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)]
    pts += noise * rng.normal(size=pts.shape)
    clutter = rng.uniform(-8, 8, size=(n_out, 2))
    P = np.vstack([pts, clutter])
    mask = np.r_[np.ones(n_in, bool), np.zeros(n_out, bool)]
    perm = rng.permutation(n)
    return P[perm], mask[perm]

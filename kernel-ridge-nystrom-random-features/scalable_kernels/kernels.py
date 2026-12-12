"""Positive-definite kernel functions evaluated on row-sample matrices."""

from __future__ import annotations

import numpy as np


def sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at zero."""
    xx = np.sum(X * X, axis=1)[:, None]
    yy = np.sum(Y * Y, axis=1)[None, :]
    return np.maximum(xx + yy - 2.0 * X @ Y.T, 0.0)


def rbf_kernel(X: np.ndarray, Y: np.ndarray | None = None, gamma: float = 1.0) -> np.ndarray:
    """Gaussian kernel exp(-gamma ||x-y||^2)."""
    Y = X if Y is None else Y
    return np.exp(-gamma * sq_dists(X, Y))


def laplacian_kernel(X: np.ndarray, Y: np.ndarray | None = None, gamma: float = 1.0) -> np.ndarray:
    """Laplacian kernel exp(-gamma ||x-y||_1)."""
    Y = X if Y is None else Y
    d = np.abs(X[:, None, :] - Y[None, :, :]).sum(axis=2)
    return np.exp(-gamma * d)


def polynomial_kernel(X: np.ndarray, Y: np.ndarray | None = None, degree: int = 3,
                      coef0: float = 1.0) -> np.ndarray:
    """Polynomial kernel (x.y + coef0)^degree."""
    Y = X if Y is None else Y
    return (X @ Y.T + coef0) ** degree


def linear_kernel(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Linear kernel x.y."""
    Y = X if Y is None else Y
    return X @ Y.T


def median_bandwidth(X: np.ndarray, max_points: int = 500, seed: int = 0) -> float:
    """Median heuristic: gamma = 1 / (2 * median pairwise distance^2)."""
    rng = np.random.default_rng(seed)
    if len(X) > max_points:
        X = X[rng.choice(len(X), max_points, replace=False)]
    d = sq_dists(X, X)
    med = np.median(d[np.triu_indices(len(X), k=1)])
    return float(1.0 / (2.0 * max(med, 1e-12)))

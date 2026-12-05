"""Initialisation strategies: k-means++ seeding, Lloyd's k-means and random soft assignments."""

from __future__ import annotations

import numpy as np


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, shape ``(n, k)``."""
    d2 = (X * X).sum(1)[:, None] - 2.0 * X @ C.T + (C * C).sum(1)[None, :]
    return np.maximum(d2, 0.0)


def kmeans_plusplus(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding (Arthur & Vassilvitskii, 2007): D^2-weighted centre sampling."""
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError("need 1 <= k <= n_samples")
    centres = np.empty((k, X.shape[1]))
    centres[0] = X[rng.integers(n)]
    closest = _sq_dists(X, centres[:1])[:, 0]
    for j in range(1, k):
        total = closest.sum()
        if total <= 0.0:  # all remaining points coincide with a centre
            idx = rng.integers(n)
        else:
            idx = rng.choice(n, p=closest / total)
        centres[j] = X[idx]
        closest = np.minimum(closest, _sq_dists(X, centres[j : j + 1])[:, 0])
    return centres


def kmeans(
    X: np.ndarray, k: int, rng: np.random.Generator, max_iter: int = 100, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, float]:
    """Lloyd's algorithm from a k-means++ start.

    Returns ``(centres, labels, inertia)``. Empty clusters are re-seeded at the
    point currently farthest from its centre.
    """
    centres = kmeans_plusplus(X, k, rng)
    labels = np.zeros(X.shape[0], dtype=int)
    for _ in range(max_iter):
        d2 = _sq_dists(X, centres)
        labels = d2.argmin(1)
        new = centres.copy()
        for j in range(k):
            mask = labels == j
            if mask.any():
                new[j] = X[mask].mean(0)
            else:
                far = d2[np.arange(len(X)), labels].argmax()
                new[j] = X[far]
                labels[far] = j
        shift = float(((new - centres) ** 2).sum())
        centres = new
        if shift <= tol:
            break
    d2 = _sq_dists(X, centres)
    labels = d2.argmin(1)
    inertia = float(d2[np.arange(len(X)), labels].sum())
    return centres, labels, inertia


def random_responsibilities(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Random row-stochastic responsibility matrix."""
    r = rng.random((n, k)) + 1e-3
    return r / r.sum(1, keepdims=True)

"""Synthetic data generators with known ground truth."""

from __future__ import annotations

import numpy as np


def make_blobs(
    n: int, centers: np.ndarray, std: float | np.ndarray, rng: np.random.Generator,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic Gaussian blobs; returns ``(X, labels)``."""
    centers = np.asarray(centers, float)
    K, d = centers.shape
    p = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float)
    labels = rng.choice(K, size=n, p=p / p.sum())
    stds = np.broadcast_to(np.asarray(std, float), (K,))
    X = centers[labels] + rng.standard_normal((n, d)) * stds[labels, None]
    return X, labels


def make_anisotropic(
    n: int, centers: np.ndarray, rng: np.random.Generator, stretch: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Blobs sheared by a random linear map per component (full covariances)."""
    centers = np.asarray(centers, float)
    K, d = centers.shape
    labels = rng.choice(K, size=n)
    X = np.empty((n, d))
    for k in range(K):
        A = rng.standard_normal((d, d)) * 0.4
        A[0, 0] += stretch * 0.3
        idx = labels == k
        X[idx] = centers[k] + rng.standard_normal((idx.sum(), d)) @ A.T
    return X, labels


def make_two_moons_noise(
    n: int, rng: np.random.Generator, noise: float = 0.08
) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaving half circles; a non-Gaussian stress test."""
    h = n // 2
    t1 = rng.random(h) * np.pi
    t2 = rng.random(n - h) * np.pi
    a = np.c_[np.cos(t1), np.sin(t1)]
    b = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
    X = np.vstack([a, b]) + rng.standard_normal((n, 2)) * noise
    return X, np.r_[np.zeros(h, int), np.ones(n - h, int)]

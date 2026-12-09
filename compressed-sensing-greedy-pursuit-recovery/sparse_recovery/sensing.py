"""Sensing matrices, sparse signal generators and measurement helpers."""
from __future__ import annotations

import numpy as np


def gaussian_matrix(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """i.i.d. N(0, 1/m) matrix; columns have unit expected norm."""
    return rng.standard_normal((m, n)) / np.sqrt(m)


def bernoulli_matrix(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Random +-1/sqrt(m) matrix (columns have exactly unit norm)."""
    return rng.choice([-1.0, 1.0], size=(m, n)) / np.sqrt(m)


def partial_dct_matrix(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """m randomly chosen rows of the orthonormal n x n DCT-II matrix."""
    k = np.arange(n)
    c = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    c *= np.sqrt(2.0 / n)
    c[0] /= np.sqrt(2.0)
    rows = np.sort(rng.choice(n, size=m, replace=False))
    A = c[rows]
    return A * np.sqrt(n / m)


def random_sparse_signal(n: int, k: int, rng: np.random.Generator,
                         min_magnitude: float = 0.5) -> np.ndarray:
    """k-sparse vector with random support and magnitudes in [min, min+1.5]."""
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    x = np.zeros(n)
    idx = rng.choice(n, size=k, replace=False)
    mag = min_magnitude + 1.5 * rng.random(k)
    x[idx] = mag * rng.choice([-1.0, 1.0], size=k)
    return x


def measure(A: np.ndarray, x: np.ndarray, noise_std: float = 0.0,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """y = A x + e with Gaussian noise of the given standard deviation."""
    y = A @ x
    if noise_std > 0:
        if rng is None:
            raise ValueError("rng required when noise_std > 0")
        y = y + noise_std * rng.standard_normal(y.shape)
    return y


def relative_error(x_hat: np.ndarray, x: np.ndarray) -> float:
    """||x_hat - x|| / ||x|| (absolute error if x == 0)."""
    d = np.linalg.norm(x_hat - x)
    nx = np.linalg.norm(x)
    return float(d / nx) if nx > 0 else float(d)


def support_of(x: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Sorted indices where |x| > tol."""
    return np.flatnonzero(np.abs(x) > tol)

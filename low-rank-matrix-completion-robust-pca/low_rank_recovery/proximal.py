"""Proximal operators and spectral utilities."""
from __future__ import annotations
import numpy as np


def soft_threshold(X: np.ndarray, tau: float) -> np.ndarray:
    """Entrywise soft thresholding: prox of tau * ||.||_1."""
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


def svt_operator(X: np.ndarray, tau: float) -> tuple[np.ndarray, int]:
    """Singular value thresholding: prox of tau * ||.||_* .

    Returns the thresholded matrix and the number of surviving singular values.
    """
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    s_thr = np.maximum(s - tau, 0.0)
    r = int(np.count_nonzero(s_thr))
    if r == 0:
        return np.zeros_like(X), 0
    return (U[:, :r] * s_thr[:r]) @ Vt[:r], r


def nuclear_norm(X: np.ndarray) -> float:
    """Sum of singular values."""
    return float(np.sum(np.linalg.svd(X, compute_uv=False)))


def effective_rank(X: np.ndarray, tol: float = 1e-6) -> int:
    """Number of singular values above tol * largest."""
    s = np.linalg.svd(X, compute_uv=False)
    if s.size == 0 or s[0] == 0:
        return 0
    return int(np.sum(s > tol * s[0]))

"""Helpers for analysing runs: rates, sparsity and problem generators."""
from __future__ import annotations

import numpy as np

from .objectives import Quadratic


def empirical_rate(values: list[float], f_star: float, lo: int = 5) -> float:
    """Slope of log(f - f*) against log(k): about -1 means an O(1/k) rate."""
    k = np.arange(len(values))
    sub = np.asarray(values) - f_star
    mask = (k >= lo) & (sub > 1e-14)
    if mask.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(k[mask] + 1), np.log(sub[mask]), 1)[0])


def linear_rate(values: list[float], f_star: float) -> float:
    """Mean per-iteration log-contraction of the suboptimality (negative = linear)."""
    sub = np.asarray(values) - f_star
    sub = sub[sub > 1e-13]
    if len(sub) < 3:
        return float("nan")
    return float(np.polyfit(np.arange(len(sub)), np.log(sub), 1)[0])


def nnz(x: np.ndarray, tol: float = 1e-9) -> int:
    """Number of entries (or singular values for matrices) above ``tol``."""
    if x.ndim == 2:
        return int((np.linalg.svd(x, compute_uv=False) > tol).sum())
    return int((np.abs(x) > tol).sum())


def random_quadratic(n: int, mu: float, seed: int = 0) -> tuple[Quadratic, float]:
    """Random PSD quadratic with smallest eigenvalue ``mu``; returns (f, L)."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.linspace(mu, 1.0, n)
    a = (q * eig) @ q.T
    b = rng.standard_normal(n) * 0.5
    return Quadratic((a + a.T) / 2, b), float(eig.max())


def sparse_regression(m: int, n: int, k: int, noise: float = 0.01, seed: int = 0):
    """Design matrix, targets and the k-sparse ground truth (l1 norm 1)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((m, n))
    w = np.zeros(n)
    idx = rng.choice(n, k, replace=False)
    w[idx] = rng.standard_normal(k)
    w /= np.abs(w).sum()
    return a, a @ w + noise * rng.standard_normal(m), w


def low_rank_observations(n1: int, n2: int, rank: int, frac: float, seed: int = 0):
    """Random low-rank matrix and a random observation mask."""
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n1, rank)) @ rng.standard_normal((rank, n2)) / np.sqrt(rank)
    mask = rng.random((n1, n2)) < frac
    rows, cols = np.nonzero(mask)
    return m, rows, cols, m[rows, cols]

"""RANSAC and Least-Median-of-Squares with a generic model interface."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .models import fit_line_total  # noqa: F401  (re-exported convenience)

Array = np.ndarray
FitFn = Callable[[Array], Array]
ResFn = Callable[[Array, Array], Array]


@dataclass
class RANSACResult:
    model: Array
    inliers: Array
    n_iter: int
    score: float


def required_iterations(inlier_ratio: float, sample_size: int, confidence: float = 0.99) -> int:
    """Trials ``N`` so that with prob. ``confidence`` one sample is outlier-free."""
    w = min(max(inlier_ratio, 0.0), 1.0) ** sample_size
    if w <= 0:
        return 10**9
    if w >= 1:
        return 1
    return max(1, math.ceil(math.log(1 - confidence) / math.log(1 - w)))


def ransac(data: Array, fit: FitFn, residual: ResFn, sample_size: int, threshold: float,
           seed: int = 0, max_iter: int = 1000, confidence: float = 0.99,
           scoring: str = "msac", refit: bool = True) -> RANSACResult:
    """Generic RANSAC.

    ``scoring`` is ``"count"`` (classic inlier count) or ``"msac"`` (truncated
    squared residual, which also ranks hypotheses with equal inlier counts).
    The iteration budget shrinks adaptively as the best inlier ratio grows.
    """
    data = np.asarray(data, float)
    n = len(data)
    rng = np.random.default_rng(seed)
    best_score, best_model, best_inl = math.inf, None, None
    budget, it = max_iter, 0
    while it < min(budget, max_iter):
        it += 1
        idx = rng.choice(n, size=sample_size, replace=False)
        model = fit(data[idx])
        res = residual(model, data)
        inl = res <= threshold
        if scoring == "count":
            score = -float(inl.sum())
        else:
            score = float(np.minimum(res**2, threshold**2).sum())
        if score < best_score:
            best_score, best_model, best_inl = score, model, inl
            budget = required_iterations(inl.mean(), sample_size, confidence)
    if best_model is None:
        raise RuntimeError("RANSAC found no hypothesis")
    if refit and best_inl.sum() >= sample_size:
        cand = fit(data[best_inl])
        inl2 = residual(cand, data) <= threshold
        if inl2.sum() >= best_inl.sum():
            best_model, best_inl = cand, inl2
    return RANSACResult(best_model, best_inl, it, best_score)


def _lin_fit(Z: Array) -> Array:
    A = np.c_[Z[:, :-1], np.ones(len(Z))]
    beta, *_ = np.linalg.lstsq(A, Z[:, -1], rcond=None)
    return beta


def _lin_res(beta: Array, Z: Array) -> Array:
    return np.abs(Z[:, -1] - np.c_[Z[:, :-1], np.ones(len(Z))] @ beta)


def ransac_linear(X: Array, y: Array, threshold: float, seed: int = 0, **kw) -> RANSACResult:
    """RANSAC for ``y = X beta + b``; the model is ``[beta..., b]``."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    Z = np.c_[X, y]
    return ransac(Z, _lin_fit, _lin_res, X.shape[1] + 1, threshold, seed=seed, **kw)


def lmeds(X: Array, y: Array, n_trials: int = 500, seed: int = 0,
          reweight: bool = True) -> RANSACResult:
    """Least Median of Squares (Rousseeuw): ~50% breakdown, no threshold needed.

    Minimises the median squared residual over elemental subsets, then optionally
    performs a reweighted least-squares step using points within 2.5 robust sigmas.
    """
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    Z = np.c_[X, y]
    n, p = len(Z), X.shape[1] + 1
    rng = np.random.default_rng(seed)
    best, best_beta = math.inf, None
    for _ in range(n_trials):
        idx = rng.choice(n, size=p, replace=False)
        beta = _lin_fit(Z[idx])
        med = float(np.median(_lin_res(beta, Z) ** 2))
        if med < best:
            best, best_beta = med, beta
    sigma = 1.4826 * (1 + 5.0 / max(n - p, 1)) * math.sqrt(best)
    inl = _lin_res(best_beta, Z) <= 2.5 * max(sigma, 1e-12)
    if reweight and inl.sum() >= p:
        best_beta = _lin_fit(Z[inl])
        inl = _lin_res(best_beta, Z) <= 2.5 * max(sigma, 1e-12)
    return RANSACResult(best_beta, inl, n_trials, best)

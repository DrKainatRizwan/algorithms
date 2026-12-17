"""Jackknife+, CV+ and exact full conformal prediction for ridge regression."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .models import Ridge


def _plus_interval(mu: np.ndarray, R: np.ndarray, alpha: float):
    """mu: (m, n) leave-out predictions per test point, R: (n,) residuals."""
    n = mu.shape[1]
    lo_vals, hi_vals = np.sort(mu - R[None, :], axis=1), np.sort(mu + R[None, :], axis=1)
    k_lo = math.floor(alpha * (n + 1))
    k_hi = math.ceil((1 - alpha) * (n + 1))
    lo = lo_vals[:, k_lo - 1] if k_lo >= 1 else np.full(len(mu), -np.inf)
    hi = hi_vals[:, k_hi - 1] if k_hi <= n else np.full(len(mu), np.inf)
    return lo, hi


class JackknifePlus:
    """Jackknife+ (Barber et al., 2021): 1-2*alpha coverage guarantee, usually ~1-alpha."""

    def __init__(self, model_factory: Callable = Ridge, alpha: float = 0.1):
        self.model_factory, self.alpha = model_factory, alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "JackknifePlus":
        n = len(X)
        self.models_, res = [], np.empty(n)
        for i in range(n):
            keep = np.arange(n) != i
            m = self.model_factory().fit(X[keep], y[keep])
            self.models_.append(m)
            res[i] = abs(y[i] - m.predict(X[i:i + 1])[0])
        self.res_ = res
        return self

    def predict_interval(self, X: np.ndarray, naive: bool = False):
        mu = np.stack([m.predict(X) for m in self.models_], axis=1)
        if naive:  # classic jackknife: centre on full-data-like mean, symmetric quantile
            q = np.quantile(self.res_, 1 - self.alpha)
            c = mu.mean(axis=1)
            return c - q, c + q
        return _plus_interval(mu, self.res_, self.alpha)


class CVPlus:
    """K-fold CV+ : cheaper analogue of the jackknife+ using K refits."""

    def __init__(self, model_factory: Callable = Ridge, alpha: float = 0.1, n_folds: int = 10):
        self.model_factory, self.alpha, self.n_folds = model_factory, alpha, n_folds

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> "CVPlus":
        n = len(X)
        folds = np.array_split(rng.permutation(n), self.n_folds)
        self.fold_of_ = np.empty(n, int)
        self.models_, self.res_ = [], np.empty(n)
        for k, idx in enumerate(folds):
            keep = np.ones(n, bool)
            keep[idx] = False
            m = self.model_factory().fit(X[keep], y[keep])
            self.models_.append(m)
            self.fold_of_[idx] = k
            self.res_[idx] = np.abs(y[idx] - m.predict(X[idx]))
        return self

    def predict_interval(self, X: np.ndarray):
        per_fold = np.stack([m.predict(X) for m in self.models_], axis=1)
        return _plus_interval(per_fold[:, self.fold_of_], self.res_, self.alpha)


def full_conformal_ridge(X: np.ndarray, y: np.ndarray, X_new: np.ndarray, alpha: float = 0.1,
                         ridge_alpha: float = 1.0, grid_size: int = 400,
                         span: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Full (transductive) conformal intervals for ridge via the linear-in-y residual trick.

    The augmented-fit residuals are affine in the candidate label, r(y) = a + b*y,
    so every candidate on a grid is tested with one hat-matrix computation per test point.
    The returned interval is the hull of accepted grid values.
    """
    n = len(X)
    pen = ridge_alpha * np.eye(X.shape[1] + 1)
    pen[0, 0] = 0.0
    centre, scale = y.mean(), y.std() + 1e-12
    grid = centre + scale * np.linspace(-span, span, grid_size)
    lo, hi = np.empty(len(X_new)), np.empty(len(X_new))
    for j, x in enumerate(X_new):
        Z = np.hstack([np.ones((n + 1, 1)), np.vstack([X, x[None, :]])])
        H = Z @ np.linalg.solve(Z.T @ Z + pen + 1e-12 * np.eye(Z.shape[1]), Z.T)
        M = np.eye(n + 1) - H
        a = M[:, :n] @ y
        b = M[:, n]
        R = np.abs(a[:, None] + b[:, None] * grid[None, :])      # (n+1, G)
        pval = (R[:n] >= R[n][None, :]).sum(axis=0) + 1
        ok = pval / (n + 1) > alpha
        if ok.any():
            lo[j], hi[j] = grid[ok].min(), grid[ok].max()
        else:
            lo[j] = hi[j] = np.nan
    return lo, hi

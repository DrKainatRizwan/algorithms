"""Iteratively reweighted least squares for M-estimation of linear models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .losses import Loss, huber, mad_scale

Array = np.ndarray


@dataclass
class MEstimatorResult:
    coef: Array
    intercept: float
    scale: float
    weights: Array
    n_iter: int
    converged: bool


def _design(X: Array, fit_intercept: bool) -> Array:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.c_[X, np.ones(len(X))] if fit_intercept else X


def _split(beta: Array, fit_intercept: bool) -> tuple[Array, float]:
    return (beta[:-1], float(beta[-1])) if fit_intercept else (beta, 0.0)


def _wls(A: Array, y: Array, w: Array) -> Array:
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    return beta


def ols(X: Array, y: Array, fit_intercept: bool = True) -> MEstimatorResult:
    """Ordinary least squares (baseline, breakdown point 0)."""
    A = _design(X, fit_intercept)
    beta = _wls(A, np.asarray(y, float), np.ones(len(A)))
    coef, b = _split(beta, fit_intercept)
    r = y - A @ beta
    return MEstimatorResult(coef, b, float(np.std(r)), np.ones(len(A)), 1, True)


def l1_regression(X: Array, y: Array, fit_intercept: bool = True, max_iter: int = 200,
                  eps: float = 1e-8) -> MEstimatorResult:
    """Least absolute deviations via IRLS with weights 1/max(|r|, eps)."""
    A = _design(X, fit_intercept)
    y = np.asarray(y, float)
    w = np.ones(len(y))
    beta = _wls(A, y, w)
    it, ok = 0, False
    for it in range(1, max_iter + 1):
        r = y - A @ beta
        w = 1.0 / np.maximum(np.abs(r), eps)
        new = _wls(A, y, w)
        if np.linalg.norm(new - beta) <= 1e-10 * (1 + np.linalg.norm(beta)):
            beta, ok = new, True
            break
        beta = new
    coef, b = _split(beta, fit_intercept)
    return MEstimatorResult(coef, b, mad_scale(y - A @ beta), w / w.max(), it, ok)


def irls(X: Array, y: Array, loss: Loss | None = None, fit_intercept: bool = True,
         init: str | Array = "l1", max_iter: int = 100, tol: float = 1e-9
         ) -> MEstimatorResult:
    """M-estimator by IRLS with a MAD residual scale re-estimated each sweep.

    ``init`` is ``"ols"``, ``"l1"`` (recommended for redescending losses, which
    otherwise can lock onto a bad local minimum) or an explicit coefficient
    vector (including the intercept as the last entry when fitted).
    """
    loss = loss or huber()
    A = _design(X, fit_intercept)
    y = np.asarray(y, float)
    if isinstance(init, str):
        start = ols(X, y, fit_intercept) if init == "ols" else l1_regression(X, y, fit_intercept)
        beta = np.r_[start.coef, start.intercept] if fit_intercept else start.coef
    else:
        beta = np.asarray(init, float).copy()
    w = np.ones(len(y))
    s, ok, it = 1.0, False, 0
    for it in range(1, max_iter + 1):
        r = y - A @ beta
        s = max(mad_scale(r), 1e-12)
        w = loss.weight(r / s)
        if w.sum() <= 0:
            break
        new = _wls(A, y, np.maximum(w, 0))
        if np.linalg.norm(new - beta) <= tol * (1 + np.linalg.norm(beta)):
            beta, ok = new, True
            break
        beta = new
    coef, b = _split(beta, fit_intercept)
    return MEstimatorResult(coef, b, s, w, it, ok)

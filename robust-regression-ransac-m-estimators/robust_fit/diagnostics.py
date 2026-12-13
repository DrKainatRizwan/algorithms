"""Leverage diagnostics and empirical breakdown experiments."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .data import contaminate

Array = np.ndarray


def hat_values(X: Array, fit_intercept: bool = True) -> Array:
    """Diagonal of the hat matrix; values >> 2p/n flag high-leverage points."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    A = np.c_[X, np.ones(len(X))] if fit_intercept else X
    Q, _ = np.linalg.qr(A)
    return (Q**2).sum(axis=1)


def coef_error(est: Array, truth: Array) -> float:
    """Euclidean error between coefficient vectors (intercept included)."""
    return float(np.linalg.norm(np.asarray(est, float) - np.asarray(truth, float)))


def breakdown_curve(estimator: Callable[[Array, Array], Array], X: Array, y: Array,
                    truth: Array, fractions, trials: int = 5, seed: int = 0,
                    leverage: bool = False) -> list[float]:
    """Median coefficient error versus contamination fraction.

    ``estimator(X, y)`` must return ``[coef..., intercept]``.
    """
    out = []
    for f in fractions:
        errs = []
        for t in range(trials):
            Xc, yc, _ = contaminate(X, y, f, seed=seed + 1000 * t + 1, leverage=leverage)
            errs.append(coef_error(estimator(Xc, yc), truth))
        out.append(float(np.median(errs)))
    return out

"""Theil-Sen, Siegel repeated-median and a multivariate subset-median estimator."""
from __future__ import annotations

import numpy as np

Array = np.ndarray


def theil_sen(x: Array, y: Array) -> tuple[float, float]:
    """Exact Theil-Sen line: median of all pairwise slopes (breakdown ~29.3%).

    O(n^2) time and memory here; O(n log n) algorithms exist (Cole et al.).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    i, j = np.triu_indices(len(x), k=1)
    dx = x[j] - x[i]
    ok = dx != 0
    slope = float(np.median((y[j] - y[i])[ok] / dx[ok]))
    return slope, float(np.median(y - slope * x))


def repeated_median(x: Array, y: Array) -> tuple[float, float]:
    """Siegel's repeated median: median over i of median over j of slope(i,j).

    Breakdown point approaches 50%.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        S = dy / dx
    S[dx == 0] = np.nan
    np.fill_diagonal(S, np.nan)
    slope = float(np.median(np.nanmedian(S, axis=1)))
    return slope, float(np.median(y - slope * x))


def theil_sen_multivariate(X: Array, y: Array, n_subsets: int = 1000, seed: int = 0
                           ) -> tuple[Array, float]:
    """Coordinate-wise median of exact fits on random (p+1)-point subsets."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape
    rng = np.random.default_rng(seed)
    A = np.c_[X, np.ones(n)]
    sols = []
    for _ in range(n_subsets):
        idx = rng.choice(n, size=p + 1, replace=False)
        M = A[idx]
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        sols.append(np.linalg.solve(M, y[idx]))
    if not sols:
        raise RuntimeError("all subsets were degenerate")
    med = np.median(np.array(sols), axis=0)
    return med[:-1], float(med[-1])

"""Dense two-phase primal simplex for small box-constrained linear programs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TOL = 1e-9


@dataclass
class LPResult:
    status: str                  # "optimal" or "infeasible"
    value: float
    x: np.ndarray | None


def _pivot(T: np.ndarray, basis: np.ndarray, row: int, col: int) -> None:
    T[row] /= T[row, col]
    factors = T[:, col].copy()
    factors[row] = 0.0
    T -= np.outer(factors, T[row])
    basis[row] = col


def _iterate(T: np.ndarray, basis: np.ndarray, ncols: int) -> None:
    """Pivot until the objective row (last) has no negative reduced cost.

    Dantzig pricing, switching to Bland's rule if progress stalls so that
    degenerate problems cannot cycle.
    """
    m = T.shape[0] - 1
    limit = 50 * (m + ncols)
    for it in range(20 * limit):
        reduced = T[-1, :ncols]
        negative = np.flatnonzero(reduced < -_TOL)
        if negative.size == 0:
            return
        col = int(negative[0]) if it > limit else int(np.argmin(reduced))
        column = T[:m, col]
        rows = np.flatnonzero(column > _TOL)
        if rows.size == 0:
            raise ArithmeticError("linear program is unbounded")
        ratios = np.maximum(T[rows, -1], 0) / column[rows]
        ties = rows[ratios <= ratios.min() + _TOL]
        row = int(ties[np.argmin(basis[ties])])
        _pivot(T, basis, row, col)
    raise ArithmeticError("simplex iteration limit reached")


def solve_lp(c: np.ndarray, A: np.ndarray, b: np.ndarray, lower: np.ndarray,
             upper: np.ndarray) -> LPResult:
    """Minimise ``c.x`` subject to ``A x <= b`` and ``lower <= x <= upper``.

    All variable bounds must be finite, so the problem is never unbounded.
    """
    if np.any(lower > upper):
        return LPResult("infeasible", np.inf, None)
    n = len(c)
    # Substitute y = x - lower >= 0 and add y <= upper - lower as rows.
    G = np.vstack([A.reshape(-1, n), np.eye(n)])
    h = np.concatenate([b - A.reshape(-1, n) @ lower, upper - lower])
    m = len(h)
    negative = np.flatnonzero(h < 0)
    k = len(negative)
    ncols = n + m
    T = np.zeros((m + 1, ncols + k + 1))
    T[:m, :n] = G
    T[:m, n:ncols] = np.eye(m)
    T[:m, -1] = h
    T[negative] *= -1.0
    basis = np.arange(n, ncols)
    if k:
        T[negative, ncols + np.arange(k)] = 1.0
        basis[negative] = ncols + np.arange(k)
        T[-1] = -T[negative].sum(axis=0)
        T[-1, ncols:ncols + k] = 0.0
        _iterate(T, basis, ncols)
        if -T[-1, -1] > 1e-7:
            return LPResult("infeasible", np.inf, None)
        for row in np.flatnonzero(basis >= ncols):  # evict zero-level artificials
            candidates = np.flatnonzero(np.abs(T[row, :ncols]) > 1e-7)
            if candidates.size:
                _pivot(T, basis, int(row), int(candidates[0]))
        T[:, ncols:ncols + k] = 0.0
    cost = np.zeros(T.shape[1])
    cost[:n] = c
    T[-1] = cost
    for row in range(m):
        if basis[row] < ncols and cost[basis[row]] != 0:
            T[-1] -= cost[basis[row]] * T[row]
    _iterate(T, basis, ncols)
    y = np.zeros(T.shape[1])
    y[basis] = T[:m, -1]
    x = np.clip(y[:n] + lower, lower, upper)
    return LPResult("optimal", float(c @ x), x)

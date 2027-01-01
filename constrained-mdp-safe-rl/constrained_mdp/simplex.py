"""Dense two-phase primal simplex for ``min c.x  s.t.  A x = b, x >= 0``.

Dantzig pricing is used by default and the solver switches permanently to
Bland's rule after a long run of degenerate pivots, which rules out cycling.
Occupancy-measure programs are highly degenerate, so this matters in practice.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOL = 1e-9


@dataclass
class SimplexResult:
    """Outcome of a solve; ``duals`` satisfies ``A.T @ duals <= c``."""

    status: str  # "optimal", "infeasible" or "unbounded"
    x: np.ndarray
    objective: float
    duals: np.ndarray
    pivots: int


def _pivot(table: np.ndarray, basis: list[int], row: int, col: int) -> None:
    table[row] /= table[row, col]
    factors = table[:, col].copy()
    factors[row] = 0.0
    table -= np.outer(factors, table[row])
    basis[row] = col


def _optimise(
    table: np.ndarray, basis: list[int], cost: np.ndarray, allowed: int, max_pivots: int
) -> tuple[str, int]:
    """Pivot until no column among the first ``allowed`` can improve ``cost``."""
    degenerate, bland = 0, False
    for count in range(max_pivots):
        reduced = cost[:allowed] - cost[basis] @ table[:, :allowed]
        candidates = np.flatnonzero(reduced < -TOL)
        if candidates.size == 0:
            return "optimal", count
        col = int(candidates[0] if bland else candidates[np.argmin(reduced[candidates])])
        column = table[:, col]
        rows = np.flatnonzero(column > TOL)
        if rows.size == 0:
            return "unbounded", count
        ratios = np.maximum(table[rows, -1], 0.0) / column[rows]
        best = ratios.min()
        ties = rows[ratios <= best + TOL]
        row = int(min(ties, key=lambda i: basis[i]))
        degenerate = degenerate + 1 if best <= TOL else 0
        bland = bland or degenerate > 2 * table.shape[0]
        _pivot(table, basis, row, col)
    raise RuntimeError("simplex exceeded its pivot limit")


def solve_standard_form(
    c: np.ndarray, A: np.ndarray, b: np.ndarray, max_pivots: int = 50_000
) -> SimplexResult:
    """Solve a linear program in standard form and return primal and duals."""
    c, A, b = (np.asarray(v, dtype=float) for v in (c, A, b))
    m, n = A.shape
    signs = np.where(b < 0, -1.0, 1.0)
    # Phase one: artificial variables form the initial identity basis.
    table = np.hstack([A * signs[:, None], np.eye(m), (b * signs)[:, None]])
    basis = list(range(n, n + m))
    phase_one = np.concatenate([np.zeros(n), np.ones(m)])
    _, first = _optimise(table, basis, phase_one, n + m, max_pivots)
    if phase_one[basis] @ table[:, -1] > 1e-7:
        return SimplexResult("infeasible", np.zeros(n), np.nan, np.zeros(m), first)
    # Drive remaining zero-level artificials out of the basis where possible;
    # a row with no eligible pivot is redundant and stays at zero.
    for row in range(m):
        if basis[row] >= n:
            usable = np.flatnonzero(np.abs(table[row, :n]) > 1e-7)
            if usable.size:
                _pivot(table, basis, row, int(usable[0]))
    phase_two = np.concatenate([c, np.zeros(m)])
    status, second = _optimise(table, basis, phase_two, n, max_pivots)
    x = np.zeros(n + m)
    x[basis] = table[:, -1]
    x = np.clip(x[:n], 0.0, None)
    if status != "optimal":
        return SimplexResult(status, x, -np.inf, np.zeros(m), first + second)
    # The artificial block of the tableau is the basis inverse.
    duals = (phase_two[basis] @ table[:, n:n + m]) * signs
    return SimplexResult(status, x, float(c @ x), duals, first + second)

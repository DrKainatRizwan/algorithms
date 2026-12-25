"""Two-phase revised simplex with dual values and infeasibility certificates.

Every decomposition method in this package is driven by dual information, so the
solver reports simplex multipliers for optimal problems, a Farkas certificate
for infeasible ones and an improving ray for unbounded ones.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

TOL = 1e-9


@dataclass
class LPResult:
    """Outcome of :func:`solve_lp`.

    ``duals[i]`` is the sensitivity of the optimal value to ``b[i]``; it is
    non-negative for ``>=`` rows and non-positive for ``<=`` rows.
    """

    status: str
    x: np.ndarray
    objective: float
    duals: np.ndarray
    farkas: np.ndarray | None = None
    ray: np.ndarray | None = None
    iterations: int = 0


class _Tableau:
    """Basis bookkeeping for the revised simplex method on ``Ax = b, x >= 0``."""

    def __init__(self, a: np.ndarray, b: np.ndarray, basis: list[int], n_real: int) -> None:
        self.a, self.b, self.basis, self.n_real = a, b, basis, n_real
        self.binv = np.linalg.inv(a[:, basis]) if len(b) else np.zeros((0, 0))
        self.xb = self.binv @ b
        self.iterations = 0

    def refactor(self) -> None:
        """Recompute the basis inverse to stop round-off from accumulating."""
        self.binv = np.linalg.inv(self.a[:, self.basis])
        self.xb = self.binv @ self.b
        self.xb[np.abs(self.xb) < TOL] = 0.0

    def optimise(self, cost: np.ndarray, max_iter: int) -> tuple[str, int]:
        """Pivot until optimal or unbounded.

        Dantzig pricing is used while the objective makes progress; after a run
        of degenerate pivots the rule switches to Bland's, which cannot cycle.
        Artificial columns (index ``>= n_real``) may leave but never re-enter.
        """
        stall = 0
        since_refactor = 0
        while self.iterations < max_iter:
            y = cost[self.basis] @ self.binv
            reduced = cost[: self.n_real] - y @ self.a[:, : self.n_real]
            reduced[[j for j in self.basis if j < self.n_real]] = 0.0
            candidates = np.flatnonzero(reduced < -TOL)
            if candidates.size == 0:
                return "optimal", -1
            bland = stall > 30
            q = int(candidates[0] if bland else candidates[np.argmin(reduced[candidates])])
            d = self.binv @ self.a[:, q]
            artificial = np.array([j >= self.n_real for j in self.basis])
            ratios = np.full(len(d), np.inf)
            positive = d > TOL
            ratios[positive] = np.maximum(self.xb[positive], 0.0) / d[positive]
            # A zero-valued artificial must not be allowed to become positive.
            ratios[artificial & (np.abs(d) > TOL) & (self.xb <= TOL)] = 0.0
            step = ratios.min() if len(ratios) else np.inf
            if not np.isfinite(step):
                return "unbounded", q
            ties = np.flatnonzero(ratios <= step + TOL)
            if bland:
                r = int(min(ties, key=lambda i: self.basis[i]))
            else:
                r = int(ties[np.argmax(np.abs(d[ties]))])
            stall = stall + 1 if step <= TOL else 0
            self.pivot(r, q, d, step)
            self.iterations += 1
            since_refactor += 1
            if since_refactor >= 40:
                self.refactor()
                since_refactor = 0
        raise RuntimeError("simplex iteration limit reached")

    def pivot(self, r: int, q: int, d: np.ndarray, step: float) -> None:
        """Replace the ``r``-th basic variable by column ``q``."""
        self.xb -= step * d
        self.xb[r] = step
        self.xb[np.abs(self.xb) < TOL] = 0.0
        row = self.binv[r] / d[r]
        self.binv -= np.outer(d, row)
        self.binv[r] = row
        self.basis[r] = q


def solve_lp(
    c: Sequence[float] | np.ndarray,
    a: np.ndarray,
    b: Sequence[float] | np.ndarray,
    senses: Sequence[str] | str,
    max_iter: int = 50_000,
) -> LPResult:
    """Minimise ``c @ x`` subject to ``a @ x (senses) b`` and ``x >= 0``.

    Args:
        c: objective coefficients, length ``n``.
        a: constraint matrix of shape ``(m, n)``.
        b: right-hand side, length ``m``.
        senses: per-row ``"<="``, ``">="`` or ``"="``; a single string applies
            to every row.
    """
    c = np.asarray(c, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = len(b), len(c)
    a = np.asarray(a, dtype=float).reshape(m, n)
    senses = [senses] * m if isinstance(senses, str) else list(senses)
    if len(senses) != m or any(s not in ("<=", ">=", "=") for s in senses):
        raise ValueError("senses must be '<=', '>=' or '=' for every row")

    sign = np.where(b < 0, -1.0, 1.0)
    slack_rows = [i for i, s in enumerate(senses) if s != "="]
    slack = np.zeros((m, len(slack_rows)))
    for k, i in enumerate(slack_rows):
        slack[i, k] = 1.0 if senses[i] == "<=" else -1.0
    body = sign[:, None] * np.hstack([a, slack])
    n_real = body.shape[1]

    basis = [-1] * m
    for k, i in enumerate(slack_rows):
        if body[i, n + k] > 0:
            basis[i] = n + k
    need = [i for i in range(m) if basis[i] < 0]
    art = np.zeros((m, len(need)))
    for k, i in enumerate(need):
        art[i, k] = 1.0
        basis[i] = n_real + k
    full = np.hstack([body, art])
    tab = _Tableau(full, sign * b, basis, n_real)

    empty = np.zeros(n)
    if need:
        phase1 = np.zeros(full.shape[1])
        phase1[n_real:] = 1.0
        tab.optimise(phase1, max_iter)
        tab.refactor()
        infeasibility = float(phase1[tab.basis] @ tab.xb)
        if infeasibility > 1e-7 * max(1.0, float(np.abs(b).max())):
            y = sign * (phase1[tab.basis] @ tab.binv)
            return LPResult("infeasible", empty, np.inf, np.zeros(m), farkas=y,
                            iterations=tab.iterations)

    cost = np.zeros(full.shape[1])
    cost[:n] = c
    status, entering = tab.optimise(cost, max_iter)
    if status == "unbounded":
        ray = np.zeros(full.shape[1])
        ray[entering] = 1.0
        ray[tab.basis] = -(tab.binv @ full[:, entering])
        return LPResult("unbounded", empty, -np.inf, np.zeros(m), ray=ray[:n],
                        iterations=tab.iterations)
    tab.refactor()
    x = np.zeros(full.shape[1])
    x[tab.basis] = tab.xb
    x = np.maximum(x[:n], 0.0)
    duals = sign * (cost[tab.basis] @ tab.binv)
    return LPResult("optimal", x, float(c @ x), duals, iterations=tab.iterations)

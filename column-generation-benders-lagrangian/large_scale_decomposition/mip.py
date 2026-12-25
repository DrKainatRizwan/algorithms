"""Best-first branch-and-bound for small mixed-integer programs.

It solves Benders master problems and provides the exact "monolithic" optima
against which the decomposition methods are validated.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .simplex import solve_lp

INT_TOL = 1e-6


@dataclass
class MIPResult:
    """Solution of a mixed-integer program."""

    status: str
    x: np.ndarray
    objective: float
    nodes: int


def solve_mip(
    c: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    senses: Sequence[str],
    integer: Sequence[int],
    max_nodes: int = 100_000,
) -> MIPResult:
    """Minimise ``c @ x`` with the variables listed in ``integer`` integral.

    Branching adds bound rows to the LP; the most fractional variable is chosen
    and nodes are explored in order of their parent's relaxation value, so the
    first time the queue's best bound reaches the incumbent we may stop.
    """
    c, a, b = np.asarray(c, float), np.asarray(a, float), np.asarray(b, float)
    n = len(c)
    a = a.reshape(len(b), n)
    best_x, best = np.zeros(n), np.inf
    counter = itertools.count()
    queue: list[tuple[float, int, tuple[tuple[int, str, float], ...]]] = [(-np.inf, 0, ())]
    nodes = 0
    while queue:
        bound, _, branches = heapq.heappop(queue)
        if bound >= best - 1e-7:
            break
        if nodes >= max_nodes:
            raise RuntimeError("branch-and-bound node limit reached")
        nodes += 1
        rows = np.zeros((len(branches), n))
        for k, (j, _, _) in enumerate(branches):
            rows[k, j] = 1.0
        res = solve_lp(c, np.vstack([a, rows]),
                       np.concatenate([b, [v for *_, v in branches]]),
                       list(senses) + [s for _, s, _ in branches])
        if res.status == "unbounded":
            return MIPResult("unbounded", best_x, -np.inf, nodes)
        if res.status != "optimal" or res.objective >= best - 1e-7:
            continue
        frac = [(abs(res.x[j] - round(res.x[j])), j) for j in integer]
        gap, j = max(frac, default=(0.0, -1))
        if gap <= INT_TOL:
            best = res.objective
            best_x = res.x.copy()
            best_x[list(integer)] = np.round(best_x[list(integer)])
            continue
        for sense, value in (("<=", np.floor(res.x[j])), (">=", np.ceil(res.x[j]))):
            child = branches + ((j, sense, float(value)),)
            heapq.heappush(queue, (res.objective, next(counter), child))
    status = "optimal" if np.isfinite(best) else "infeasible"
    return MIPResult(status, best_x, float(best), nodes)

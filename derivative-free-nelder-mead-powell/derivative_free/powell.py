"""Powell's conjugate-direction method with Brent line searches."""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, CountedObjective, Objective, Result
from .linesearch import line_minimize


def powell(f: Objective, x0, *, max_evals: int = 5000, ftol: float = 1e-12,
           step: float = 1.0, line_tol: float = 1e-9) -> Result:
    """Minimise ``f`` by successive line minimisations along an evolving basis.

    After each sweep the direction of largest decrease is replaced by the net
    displacement of the sweep, unless Powell's criterion says that would make
    the set nearly linearly dependent (the classical safeguard).
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    obj = CountedObjective(f, max_evals)
    dirs = np.eye(n)
    nit = 0
    try:
        fx = obj(x)
        while True:
            nit += 1
            x_start, f_start = x.copy(), fx
            biggest, biggest_i = 0.0, 0
            for i in range(n):
                f_before = fx
                x, fx, _ = line_minimize(obj, x, dirs[i], fx, step, line_tol)
                if f_before - fx > biggest:
                    biggest, biggest_i = f_before - fx, i
            if 2.0 * (f_start - fx) <= ftol * (abs(f_start) + abs(fx)) + 1e-300:
                return obj.result(nit, True, "converged")
            d_new = x - x_start
            norm = np.linalg.norm(d_new)
            if norm == 0:
                return obj.result(nit, True, "converged")
            x_ext = x + d_new
            f_ext = obj(x_ext)
            if f_ext < f_start:
                t = 2.0 * (f_start - 2.0 * fx + f_ext) * (f_start - fx - biggest) ** 2 \
                    - biggest * (f_start - f_ext) ** 2
                if t < 0:
                    x, fx, _ = line_minimize(obj, x, d_new / norm, fx, step, line_tol)
                    dirs[biggest_i] = dirs[-1]
                    dirs[-1] = d_new / norm
    except BudgetExhausted:
        return obj.result(nit, False, "evaluation budget exhausted")

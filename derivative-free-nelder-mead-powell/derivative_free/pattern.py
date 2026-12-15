"""Direct search: generalised pattern search with coordinate and random polling."""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, CountedObjective, Objective, Result


def positive_spanning_set(n: int, kind: str = "maximal") -> np.ndarray:
    """Positive basis: 'maximal' = {±e_i} (2n), 'minimal' = simplex-like (n+1)."""
    if kind == "maximal":
        return np.vstack([np.eye(n), -np.eye(n)])
    if kind == "minimal":
        d = np.vstack([np.eye(n), -np.ones((1, n))])
        return d
    raise ValueError(kind)


def pattern_search(f: Objective, x0, *, step: float = 1.0, max_evals: int = 5000,
                   tol: float = 1e-8, basis: str = "maximal", expand: float = 2.0,
                   contract: float = 0.5, opportunistic: bool = True) -> Result:
    """Compass/generalised pattern search (Torczon; Kolda-Lewis-Torczon).

    Each iteration polls ``x + step * d`` over a positive spanning set. A
    successful poll moves the centre (and optionally expands); an unsuccessful
    one contracts the mesh. Stops when the step falls below ``tol``.
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    D = positive_spanning_set(n, basis)
    obj = CountedObjective(f, max_evals)
    nit = 0
    try:
        fx = obj(x)
        while step > tol:
            nit += 1
            improved = False
            best_x, best_f = x, fx
            for d in D:
                y = x + step * d
                fy = obj(y)
                if fy < best_f:
                    best_x, best_f, improved = y, fy, True
                    if opportunistic:
                        break
            if improved:
                x, fx = best_x, best_f
                step *= expand
            else:
                step *= contract
        return obj.result(nit, True, "mesh size below tolerance")
    except BudgetExhausted:
        return obj.result(nit, False, "evaluation budget exhausted")


def random_pattern_search(f: Objective, x0, *, step: float = 1.0, max_evals: int = 5000,
                          tol: float = 1e-8, seed: int = 0) -> Result:
    """Polls with a fresh random orthonormal ± basis each iteration (randomised direct search)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    obj = CountedObjective(f, max_evals)
    nit = 0
    try:
        fx = obj(x)
        while step > tol:
            nit += 1
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            D = np.vstack([Q.T, -Q.T])
            success = False
            for d in D:
                y = x + step * d
                fy = obj(y)
                if fy < fx:
                    x, fx, success = y, fy, True
                    break
            step = step * 2.0 if success else step * 0.5
        return obj.result(nit, True, "mesh size below tolerance")
    except BudgetExhausted:
        return obj.result(nit, False, "evaluation budget exhausted")

"""Nelder-Mead simplex search with optional dimension-adaptive coefficients."""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, CountedObjective, Objective, Result


def initial_simplex(x0: np.ndarray, scale: float = 0.05) -> np.ndarray:
    """Right-angled simplex of Gao & Han style: perturb each coordinate by 5%."""
    n = len(x0)
    s = np.tile(x0, (n + 1, 1))
    for i in range(n):
        s[i + 1, i] = x0[i] * (1 + scale) if x0[i] != 0 else 0.00025
    return s


def nelder_mead(f: Objective, x0, *, max_evals: int = 5000, xtol: float = 1e-8,
                ftol: float = 1e-10, adaptive: bool = True,
                simplex: np.ndarray | None = None) -> Result:
    """Minimise ``f`` with the Nelder-Mead method.

    With ``adaptive=True`` the reflection/expansion/contraction/shrink
    coefficients follow Gao & Han (2012): 1, 1+2/n, 0.75-1/(2n), 1-1/n, which
    markedly improves behaviour in higher dimensions.
    """
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)
    if adaptive:
        alpha, beta, gamma, delta = 1.0, 1 + 2 / n, 0.75 - 1 / (2 * n), 1 - 1 / n
    else:
        alpha, beta, gamma, delta = 1.0, 2.0, 0.5, 0.5
    obj = CountedObjective(f, max_evals)
    sim = initial_simplex(x0) if simplex is None else np.array(simplex, dtype=float)
    nit = 0
    try:
        fs = np.array([obj(p) for p in sim])
        while True:
            order = np.argsort(fs, kind="stable")
            sim, fs = sim[order], fs[order]
            if (np.max(np.abs(sim[1:] - sim[0])) <= xtol and
                    np.max(np.abs(fs[1:] - fs[0])) <= ftol):
                return obj.result(nit, True, "converged")
            nit += 1
            c = sim[:-1].mean(axis=0)
            xr = c + alpha * (c - sim[-1])
            fr = obj(xr)
            if fs[0] <= fr < fs[-2]:
                sim[-1], fs[-1] = xr, fr
            elif fr < fs[0]:
                xe = c + beta * (xr - c)
                fe = obj(xe)
                sim[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
            else:
                if fr < fs[-1]:  # outside contraction
                    xc = c + gamma * (xr - c)
                    fc = obj(xc)
                    ok = fc <= fr
                else:  # inside contraction
                    xc = c - gamma * (c - sim[-1])
                    fc = obj(xc)
                    ok = fc < fs[-1]
                if ok:
                    sim[-1], fs[-1] = xc, fc
                else:
                    for i in range(1, n + 1):
                        sim[i] = sim[0] + delta * (sim[i] - sim[0])
                        fs[i] = obj(sim[i])
    except BudgetExhausted:
        return obj.result(nit, False, "evaluation budget exhausted")

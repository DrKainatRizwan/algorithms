"""Receding-horizon control built on warm-started iLQR."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .costs import QuadraticCost
from .dynamics import System
from .ilqr import ilqr

Array = np.ndarray


@dataclass
class MPCResult:
    X: Array
    U: Array
    total_cost: float


def run_mpc(system: System, cost: QuadraticCost, x0: Array, U_init: Array, steps: int,
            horizon: int, noise: Array | None = None, inner_iters: int = 5,
            u_min: Array | None = None, u_max: Array | None = None) -> MPCResult:
    """Apply the first control of a re-optimised ``horizon``-step plan at every step.

    The plan is warm-started from the previous solution shifted by one step.
    ``cost`` supplies the stage/terminal weights; ``U_init`` seeds the first plan.
    """
    x = np.asarray(x0, dtype=float)
    plan = np.array(U_init[:horizon], dtype=float)
    X = [x.copy()]
    U = []
    for t in range(steps):
        res = ilqr(system, cost, x, plan, max_iter=inner_iters, u_min=u_min, u_max=u_max)
        u = res.U[0]
        U.append(u)
        x = system.step(x, u)
        if noise is not None:
            x = x + noise[t]
        X.append(x.copy())
        plan = np.vstack([res.U[1:], res.U[-1:]])
    Xa, Ua = np.array(X), np.array(U)
    return MPCResult(Xa, Ua, cost.total(Xa, Ua))

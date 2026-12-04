"""Euclidean projections and projected gradient descent (the baseline FW avoids)."""
from __future__ import annotations

from typing import Callable

import numpy as np


def project_simplex(v: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Project onto {x >= 0, sum x = radius} in O(n log n) (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - radius
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    theta = css[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)


def project_l1_ball(v: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Project onto the l1 ball by simplex projection of |v|."""
    if np.abs(v).sum() <= radius:
        return v.copy()
    return np.sign(v) * project_simplex(np.abs(v), radius)


def projected_gradient(obj, project: Callable[[np.ndarray], np.ndarray],
                       x0: np.ndarray, lipschitz: float, iters: int = 200) -> tuple[np.ndarray, list[float]]:
    """Projected gradient descent with constant step 1/L; returns (x, f history)."""
    x = project(x0)
    hist = [obj.value(x)]
    for _ in range(iters):
        x = project(x - obj.grad(x) / lipschitz)
        hist.append(obj.value(x))
    return x, hist

"""Influence functions: predicting the effect of deleting training points.

Deleting a group ``G`` removes ``sum_{i in G} [grad l_i(w) + lam w]`` from the
stationarity condition.  A single linear solve then approximates the retrained
model (Cook and Weisberg 1982; Koh and Liang 2017).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .data import Dataset
from .objective import LogisticObjective


def conjugate_gradient(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    tol: float = 1e-10,
    max_iter: int | None = None,
) -> np.ndarray:
    """Solve ``A x = rhs`` for symmetric positive definite ``A`` given ``v -> A v``."""
    x = np.zeros_like(rhs, dtype=float)
    r = rhs.astype(float).copy()
    p = r.copy()
    rs = r @ r
    target = tol * max(np.linalg.norm(rhs), 1e-300)
    for _ in range(max_iter or 10 * rhs.size):
        if np.sqrt(rs) <= target:
            break
        Ap = matvec(p)
        alpha = rs / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rs_new = r @ r
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


def parameter_change(
    objective: LogisticObjective,
    w: np.ndarray,
    data: Dataset,
    removed: np.ndarray,
    method: str = "newton",
) -> np.ndarray:
    """Estimate ``w_retrained - w`` after deleting the rows ``removed``.

    Args:
        objective: training objective.
        w: minimiser on ``data``.
        data: full training set.
        removed: distinct indices to delete.
        method: ``"influence"`` uses the Hessian of the full data (first order),
            ``"newton"`` uses the Hessian of the retained data, and ``"cg"`` is
            the latter computed matrix-free with Hessian-vector products.
    """
    removed = np.asarray(removed, dtype=int)
    group = data.subset(removed)
    delta = objective.sample_gradients(w, group).sum(axis=0)
    delta += objective.lam * len(group) * w
    if method == "influence":
        return np.linalg.solve(objective.hessian(w, data), delta)
    retained = data.without(removed)
    if method == "newton":
        return np.linalg.solve(objective.hessian(w, retained), delta)
    if method == "cg":
        d = objective.curvature(w, retained)
        reg = objective.lam * len(retained)
        return conjugate_gradient(
            lambda v: retained.X.T @ (d * (retained.X @ v)) + reg * v, delta
        )
    raise ValueError(f"unknown method: {method}")


def influence_on_loss(
    objective: LogisticObjective, w: np.ndarray, data: Dataset, test: Dataset
) -> np.ndarray:
    """First-order change in total test loss from deleting each training point.

    A positive entry marks a helpful point (deleting it raises the test loss).
    One solve with the test gradient serves all training points at once.
    """
    test_grad = objective.sample_gradients(w, test).sum(axis=0)
    s = np.linalg.solve(objective.hessian(w, data), test_grad)
    per_sample = objective.sample_gradients(w, data) + objective.lam * w
    return per_sample @ s

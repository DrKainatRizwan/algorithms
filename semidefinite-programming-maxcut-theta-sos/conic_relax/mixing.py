"""Low-rank Burer-Monteiro solver for the Max-Cut relaxation (the mixing method)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .graphs import Graph
from .maxcut import dual_bound


@dataclass
class MixingResult:
    """Low-rank factor, its objective value and a certified upper bound."""

    vectors: np.ndarray
    objective: float
    upper_bound: float
    sweeps: int


def mixing_method(graph: Graph, rank: int | None = None, max_sweeps: int = 500,
                  tol: float = 1e-9, seed: int = 0) -> MixingResult:
    """Coordinate ascent on unit vectors ``v_i`` in ``R^rank``.

    Each update ``v_i <- -g_i / |g_i|`` with ``g_i = sum_j w_ij v_j`` is the exact
    maximiser over one vector, so the objective is monotone.  The default rank
    exceeds ``sqrt(2n)``, above which spurious local optima generically vanish.
    """
    n, w = graph.n, graph.weights
    rank = rank if rank is not None else int(np.ceil(np.sqrt(2 * n))) + 1
    if rank < 1:
        raise ValueError("rank must be positive")
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, rank))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    total = w.sum()

    def objective() -> float:
        return float(total - np.sum(v * (w @ v))) / 4.0

    value = objective()
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        for i in range(n):
            g = w[i] @ v
            norm = np.linalg.norm(g)
            if norm > 1e-12:
                v[i] = -g / norm
        updated = objective()
        done = updated - value <= tol * max(1.0, abs(updated))
        value = updated
        if done:
            break
    cost = graph.laplacian() / 4.0
    diagonal = np.sum(v * (cost @ v), axis=1)
    return MixingResult(v, value, dual_bound(cost, diagonal), sweeps)

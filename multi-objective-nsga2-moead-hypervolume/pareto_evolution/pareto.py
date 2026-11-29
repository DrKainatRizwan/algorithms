"""Pareto dominance utilities: non-dominated sorting and crowding distance."""
from __future__ import annotations

import numpy as np


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if objective vector ``a`` Pareto-dominates ``b`` (minimisation)."""
    return bool(np.all(a <= b) and np.any(a < b))


def non_dominated_mask(f: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows of ``f`` (duplicates are all kept). O(N^2 M)."""
    n = f.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        le = np.all(f <= f[i], axis=1)
        lt = np.any(f < f[i], axis=1)
        if np.any(le & lt):
            mask[i] = False
    return mask


def fast_non_dominated_sort(f: np.ndarray) -> list[np.ndarray]:
    """Deb's fast non-dominated sort. Returns a list of index arrays, one per front."""
    n = f.shape[0]
    # dom[i, j] is True when i dominates j
    le = np.all(f[:, None, :] <= f[None, :, :], axis=2)
    lt = np.any(f[:, None, :] < f[None, :, :], axis=2)
    dom = le & lt
    count = dom.sum(axis=0).astype(int)  # number of solutions dominating each j
    fronts: list[np.ndarray] = []
    current = np.flatnonzero(count == 0)
    assigned = 0
    while current.size:
        fronts.append(current)
        assigned += current.size
        count = count - dom[current].sum(axis=0)
        count[current] = -1  # never revisit
        current = np.flatnonzero(count == 0)
    assert assigned == n
    return fronts


def crowding_distance(f: np.ndarray) -> np.ndarray:
    """Crowding distance of each row within a single front (boundary points get inf)."""
    n, m = f.shape
    dist = np.zeros(n)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for k in range(m):
        order = np.argsort(f[:, k], kind="stable")
        span = f[order[-1], k] - f[order[0], k]
        dist[order[0]] = dist[order[-1]] = np.inf
        if span <= 0:
            continue
        dist[order[1:-1]] += (f[order[2:], k] - f[order[:-2], k]) / span
    return dist

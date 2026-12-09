"""Matrix diagnostics and empirical phase-transition experiments."""
from __future__ import annotations

from itertools import combinations
from typing import Callable

import numpy as np

from .sensing import random_sparse_signal, relative_error


def mutual_coherence(A: np.ndarray) -> float:
    """max_{i != j} |<a_i, a_j>| / (||a_i|| ||a_j||)."""
    An = A / np.linalg.norm(A, axis=0)
    G = np.abs(An.T @ An)
    np.fill_diagonal(G, 0.0)
    return float(G.max())


def welch_bound(m: int, n: int) -> float:
    """Lower bound sqrt((n - m) / (m (n - 1))) on mutual coherence."""
    return float(np.sqrt((n - m) / (m * (n - 1))))


def exact_recovery_coherence_bound(mu: float) -> int:
    """Largest k with k < (1 + 1/mu)/2: OMP/BP recover every k-sparse x."""
    if mu <= 0:
        raise ValueError("coherence must be positive")
    bound = 0.5 * (1.0 + 1.0 / mu)
    k = int(np.ceil(bound)) - 1
    return max(k, 0)


def estimate_rip_constant(A: np.ndarray, k: int, rng: np.random.Generator,
                          trials: int = 500, exhaustive_limit: int = 5000) -> float:
    """Lower estimate of the order-k restricted isometry constant delta_k.

    Enumerates all supports if there are at most ``exhaustive_limit`` of
    them (exact), otherwise samples ``trials`` random supports.
    """
    n = A.shape[1]
    from math import comb
    if comb(n, k) <= exhaustive_limit:
        supports = combinations(range(n), k)
    else:
        supports = (rng.choice(n, size=k, replace=False) for _ in range(trials))
    delta = 0.0
    for S in supports:
        s = np.linalg.svd(A[:, list(S)], compute_uv=False)
        delta = max(delta, abs(s[0] ** 2 - 1), abs(s[-1] ** 2 - 1))
    return float(delta)


def success_rate(solver: Callable[[np.ndarray, np.ndarray, int], object],
                 matrix_fn: Callable[[int, int, np.random.Generator], np.ndarray],
                 m: int, n: int, k: int, trials: int, seed: int = 0,
                 threshold: float = 1e-3) -> float:
    """Fraction of trials with relative error below ``threshold``."""
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(trials):
        A = matrix_fn(m, n, rng)
        x = random_sparse_signal(n, k, rng)
        res = solver(A, A @ x, k)
        ok += relative_error(res.x, x) < threshold
    return ok / trials


def phase_transition_grid(solver, matrix_fn, n: int, deltas: list[float],
                          rhos: list[float], trials: int, seed: int = 0) -> np.ndarray:
    """Success probability over the Donoho-Tanner grid.

    delta = m/n (undersampling), rho = k/m (relative sparsity).
    Returns array of shape (len(rhos), len(deltas)).
    """
    out = np.zeros((len(rhos), len(deltas)))
    for j, d in enumerate(deltas):
        m = max(int(round(d * n)), 2)
        for i, r in enumerate(rhos):
            k = max(int(round(r * m)), 1)
            out[i, j] = success_rate(solver, matrix_fn, m, n, k, trials, seed + 31 * i + 7 * j)
    return out

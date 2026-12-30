"""Classical Markov-chain baselines: stationary laws, gaps and hitting times."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .graphs import Graph


def transition_matrix(graph: Graph, laziness: float = 0.0) -> np.ndarray:
    """Row-stochastic matrix of the (optionally lazy) simple random walk."""
    if not 0.0 <= laziness < 1.0:
        raise ValueError("laziness must lie in [0, 1)")
    degrees = graph.degrees
    if np.any(degrees == 0):
        raise ValueError("isolated vertices have no outgoing transition")
    p = graph.adjacency() / degrees[:, None]
    return laziness * np.eye(graph.n) + (1.0 - laziness) * p


def stationary_distribution(p: np.ndarray) -> np.ndarray:
    """Solve ``pi P = pi`` with ``sum(pi) = 1`` for an irreducible chain."""
    n = p.shape[0]
    a = np.vstack([p.T - np.eye(n), np.ones((1, n))])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(a, b, rcond=None)
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def spectral_gap(p: np.ndarray) -> float:
    """``1 - lambda_2`` of a reversible chain via its symmetrised form."""
    pi = stationary_distribution(p)
    root = np.sqrt(pi)
    sym = root[:, None] * p / root[None, :]
    values = np.linalg.eigvalsh((sym + sym.T) / 2.0)
    return float(1.0 - values[-2])


def hitting_times(p: np.ndarray, marked: Sequence[int]) -> np.ndarray:
    """Expected number of steps to reach ``marked`` from every vertex.

    Solves ``(I - P_UU) h = 1`` on the unmarked block ``U``.
    """
    n = p.shape[0]
    if not marked:
        raise ValueError("at least one vertex must be marked")
    unmarked = np.setdiff1d(np.arange(n), np.asarray(marked))
    h = np.zeros(n)
    if unmarked.size:
        block = np.eye(unmarked.size) - p[np.ix_(unmarked, unmarked)]
        h[unmarked] = np.linalg.solve(block, np.ones(unmarked.size))
    return h


def mean_hitting_time(p: np.ndarray, marked: Sequence[int]) -> float:
    """Hitting time of ``marked`` averaged over a stationary start."""
    return float(stationary_distribution(p) @ hitting_times(p, marked))


def evolve_distribution(p: np.ndarray, start: np.ndarray, steps: int) -> np.ndarray:
    """Distribution after ``steps`` transitions from ``start``."""
    dist = np.asarray(start, dtype=float)
    for _ in range(steps):
        dist = dist @ p
    return dist

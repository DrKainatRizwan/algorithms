"""Colour coding (Alon, Yuster and Zwick) for paths on ``k`` vertices.

Vertices receive random colours from ``[k]``; a dynamic programme over colour
subsets finds *colourful* paths (all colours distinct, hence simple) in
``O(2^k m)`` time.  A fixed path is colourful with probability ``k!/k^k``.
"""

from __future__ import annotations

import math

import numpy as np

from .graph import Graph


def success_probability(k: int) -> float:
    """Probability that a given k-vertex path receives k distinct colours."""
    return math.factorial(k) / k**k


def trials_needed(k: int, failure: float) -> int:
    """Independent colourings required to miss an existing path w.p. <= failure."""
    if not 0 < failure < 1:
        raise ValueError("failure must lie in (0, 1)")
    p = success_probability(k)
    if p >= 1.0:
        return 1
    return math.ceil(math.log(failure) / math.log1p(-p))


def _adjacency(g: Graph) -> tuple[list[int], np.ndarray]:
    order = g.vertices
    index = {v: i for i, v in enumerate(order)}
    matrix = np.zeros((len(order), len(order)), dtype=bool)
    for u, v in g.edges():
        matrix[index[u], index[v]] = matrix[index[v], index[u]] = True
    return order, matrix


def _masks_by_size(k: int) -> list[int]:
    return sorted(range(1, 1 << k), key=lambda m: (bin(m).count("1"), m))


def _colourful_table(weights: np.ndarray, colours: np.ndarray, k: int) -> np.ndarray:
    """``table[S, v]``: lightest path ending at v using exactly the colours S."""
    table = np.full((1 << k, len(colours)), np.inf)
    table[1 << colours, np.arange(len(colours))] = 0.0
    for mask in _masks_by_size(k):
        if mask & (mask - 1) == 0:
            continue
        ends = np.nonzero((mask >> colours) & 1)[0]
        if ends.size == 0:
            continue
        previous = mask ^ (1 << colours[ends])
        table[mask, ends] = np.min(table[previous] + weights[:, ends].T, axis=1)
    return table


def min_weight_k_path(g: Graph, k: int, rng: np.random.Generator,
                      weights: dict[tuple[int, int], float] | None = None,
                      failure: float = 0.01,
                      stop_at_first: bool = False) -> tuple[float, list[int]] | None:
    """Lightest simple path on ``k`` vertices, correct w.p. >= 1 - failure.

    ``weights`` maps edges ``(u, v)`` with ``u < v`` to costs (default 1).  The
    returned path is always genuine; only optimality/existence is randomised.
    """
    if k < 1:
        raise ValueError("k must be positive")
    if k > len(g):
        return None
    order, matrix = _adjacency(g)
    cost = np.where(matrix, 1.0, np.inf)
    if weights is not None:
        index = {v: i for i, v in enumerate(order)}
        for u, v in g.edges():
            cost[index[u], index[v]] = cost[index[v], index[u]] = weights[(u, v)]
    best: tuple[float, list[int]] | None = None
    full = (1 << k) - 1
    for _ in range(trials_needed(k, failure)):
        colours = rng.integers(k, size=len(order))
        table = _colourful_table(cost, colours, k)
        end = int(np.argmin(table[full]))
        value = float(table[full, end])
        if not np.isfinite(value) or (best is not None and value >= best[0]):
            continue
        path, mask = [end], full
        while len(path) < k:
            v = path[-1]
            mask ^= 1 << int(colours[v])
            path.append(int(np.argmin(table[mask] + cost[:, v])))
        best = (value, [order[i] for i in reversed(path)])
        if stop_at_first:
            break
    return best


def find_k_path(g: Graph, k: int, rng: np.random.Generator,
                failure: float = 0.01) -> list[int] | None:
    """A simple path on ``k`` vertices, or ``None`` (one-sided error)."""
    found = min_weight_k_path(g, k, rng, failure=failure, stop_at_first=True)
    return None if found is None else found[1]


def count_paths_estimate(g: Graph, k: int, trials: int,
                         rng: np.random.Generator) -> tuple[float, float]:
    """Unbiased estimate of the number of k-vertex paths and its standard error.

    Counts colourful paths exactly for each colouring and rescales by the
    probability of being colourful.
    """
    if k < 2 or trials < 2:
        raise ValueError("need k >= 2 and at least two trials")
    order, matrix = _adjacency(g)
    adjacency = matrix.astype(float)
    n = len(order)
    samples = np.empty(trials)
    for t in range(trials):
        colours = rng.integers(k, size=n)
        table = np.zeros((1 << k, n))
        table[1 << colours, np.arange(n)] = 1.0
        for mask in _masks_by_size(k):
            ends = np.nonzero((mask >> colours) & 1)[0]
            if mask & (mask - 1) and ends.size:
                previous = mask ^ (1 << colours[ends])
                table[mask, ends] = np.sum(table[previous] * adjacency[:, ends].T, axis=1)
        # Each undirected path is generated once from either end.
        samples[t] = table[-1].sum() / 2.0 / success_probability(k)
    return float(samples.mean()), float(samples.std(ddof=1) / math.sqrt(trials))

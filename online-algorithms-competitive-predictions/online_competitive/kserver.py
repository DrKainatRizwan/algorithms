"""The k-server problem: work functions, double coverage and greedy.

A configuration is a set of ``k`` distinct points of a finite metric.  The work
function ``w_t(C)`` is the cheapest way to serve the first ``t`` requests and
finish in ``C``; its minimum is the offline optimum.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, permutations

import numpy as np


def line_metric(coords: Sequence[float]) -> np.ndarray:
    """Distance matrix of points on the real line."""
    x = np.asarray(coords, dtype=float)
    return np.abs(x[:, None] - x[None, :])


def euclidean_metric(points: np.ndarray) -> np.ndarray:
    """Distance matrix of points in Euclidean space."""
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


def matching_cost(dist: np.ndarray, src: Sequence[int], dst: Sequence[int]) -> float:
    """Minimum total distance to move servers from ``src`` to ``dst``."""
    return float(min(sum(dist[a, b] for a, b in zip(src, p)) for p in permutations(dst)))


class WorkFunction:
    """Incrementally maintained work function over all k-point configurations."""

    def __init__(self, dist: np.ndarray, start: Sequence[int]) -> None:
        self.dist = dist
        n, k = len(dist), len(start)
        if len(set(start)) != k:
            raise ValueError("initial servers must occupy distinct points")
        self.configs = list(combinations(range(n), k))
        self.index = {c: i for i, c in enumerate(self.configs)}
        self.values = np.array([matching_cost(dist, start, c) for c in self.configs])
        # For each request r: w(C) = min over y in C of w(C - y + r) + d(r, y).
        self._pred = np.empty((n, len(self.configs), k), dtype=np.intp)
        self._cost = np.empty((n, len(self.configs), k))
        for r in range(n):
            for i, config in enumerate(self.configs):
                for j, y in enumerate(config):
                    if r in config:
                        self._pred[r, i, j], self._cost[r, i, j] = i, 0.0
                    else:
                        other = tuple(sorted(config[:j] + (r,) + config[j + 1 :]))
                        self._pred[r, i, j] = self.index[other]
                        self._cost[r, i, j] = dist[r, y]

    def update(self, request: int) -> None:
        """Extend the work function by one request."""
        self.values = (self.values[self._pred[request]] + self._cost[request]).min(axis=1)

    def value(self, config: Sequence[int]) -> float:
        """``w_t`` evaluated at ``config``."""
        return float(self.values[self.index[tuple(sorted(config))]])

    def optimum(self) -> float:
        """Offline optimal cost of the requests seen so far."""
        return float(self.values.min())


def offline_optimum(dist: np.ndarray, start: Sequence[int], requests: Sequence[int]) -> float:
    """Exact offline cost by dynamic programming."""
    wf = WorkFunction(dist, start)
    for r in requests:
        wf.update(r)
    return wf.optimum()


def work_function_algorithm(
    dist: np.ndarray, start: Sequence[int], requests: Sequence[int]
) -> float:
    """WFA: move the server minimising ``w_t(new config) + distance``.

    (2k-1)-competitive on every metric (Koutsoupias and Papadimitriou, 1995).
    """
    wf = WorkFunction(dist, start)
    servers = list(start)
    total = 0.0
    for r in requests:
        wf.update(r)
        if r in servers:
            continue

        def score(i: int) -> float:
            moved = servers[:i] + [r] + servers[i + 1 :]
            return wf.value(moved) + float(dist[servers[i], r])

        best = min(range(len(servers)), key=score)
        total += float(dist[servers[best], r])
        servers[best] = r
    return total


def greedy(dist: np.ndarray, start: Sequence[int], requests: Sequence[int]) -> float:
    """Always move the closest server (not competitive)."""
    servers = list(start)
    total = 0.0
    for r in requests:
        best = min(range(len(servers)), key=lambda i: dist[servers[i], r])
        total += float(dist[servers[best], r])
        servers[best] = r
    return total


def double_coverage(
    coords: Sequence[float], start: Sequence[int], requests: Sequence[int]
) -> float:
    """Double coverage on the line, k-competitive (Chrobak et al., 1991).

    Servers move continuously and need not rest on metric points.  A request
    between two servers pulls both towards it at equal speed.
    """
    servers = sorted(float(coords[s]) for s in start)
    total = 0.0
    for r in requests:
        x = float(coords[r])
        if x <= servers[0]:
            total += servers[0] - x
            servers[0] = x
        elif x >= servers[-1]:
            total += x - servers[-1]
            servers[-1] = x
        else:
            right = next(i for i, s in enumerate(servers) if s >= x)
            left = right - 1
            step = min(x - servers[left], servers[right] - x)
            servers[left] += step
            servers[right] -= step
            total += 2 * step
    return total

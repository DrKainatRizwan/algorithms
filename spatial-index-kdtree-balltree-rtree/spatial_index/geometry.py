"""Shared geometric primitives, result heap and instrumentation counters."""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class Stats:
    """Work counters reset by every query so indexes can be compared fairly."""

    dist_evals: int = 0
    nodes_visited: int = 0

    def reset(self) -> None:
        self.dist_evals = 0
        self.nodes_visited = 0


def sq_dists(points: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances from ``q`` to each row of ``points``."""
    diff = points - q
    return np.einsum("ij,ij->i", diff, diff)


def box_min_sq_dist(q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Squared distance from ``q`` to the axis-aligned box ``[lo, hi]``."""
    d = np.maximum(np.maximum(lo - q, q - hi), 0.0)
    return float(d @ d)


def boxes_intersect(lo1: np.ndarray, hi1: np.ndarray, lo2: np.ndarray, hi2: np.ndarray) -> bool:
    """True when two closed boxes overlap."""
    return bool(np.all(lo1 <= hi2) and np.all(lo2 <= hi1))


def box_contains_box(olo: np.ndarray, ohi: np.ndarray, ilo: np.ndarray, ihi: np.ndarray) -> bool:
    """True when the outer box fully contains the inner one."""
    return bool(np.all(olo <= ilo) and np.all(ihi <= ohi))


def box_volume(lo: np.ndarray, hi: np.ndarray) -> float:
    """Volume (area in 2-D) of a box."""
    return float(np.prod(hi - lo))


def in_box_mask(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Boolean mask of the rows of ``points`` inside the closed box."""
    return np.all((points >= lo) & (points <= hi), axis=1)


class KnnHeap:
    """Bounded max-heap keeping the k best (distance, index) pairs.

    Ties on distance are broken by the smaller index so every index returns
    exactly the same answer as brute force.
    """

    def __init__(self, k: int) -> None:
        self.k = k
        self._h: list[tuple[float, int]] = []

    def push(self, d2: float, idx: int) -> None:
        item = (-d2, -idx)
        if len(self._h) < self.k:
            heapq.heappush(self._h, item)
        elif item > self._h[0]:
            heapq.heapreplace(self._h, item)

    def bound(self) -> float:
        """Current pruning bound (squared); infinite until the heap is full."""
        return -self._h[0][0] if len(self._h) == self.k else float("inf")

    def result(self) -> list[tuple[float, int]]:
        """Sorted list of ``(euclidean distance, index)``."""
        out = sorted((-a, -b) for a, b in self._h)
        return [(float(np.sqrt(d)), i) for d, i in out]

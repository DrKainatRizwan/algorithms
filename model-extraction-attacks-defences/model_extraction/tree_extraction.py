"""Path-finding extraction of decision trees (Tramer et al. 2016)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .oracle import Oracle


@dataclass
class ExtractedTree:
    """A tree recovered as a set of leaf boxes."""

    ids: np.ndarray
    lows: np.ndarray
    highs: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Leaf identifier for each row, or ``-1`` outside every known box."""
        inside = np.all((x[:, None, :] >= self.lows) & (x[:, None, :] < self.highs), axis=2)
        return np.where(inside.any(axis=1), self.ids[inside.argmax(axis=1)], -1)

    @property
    def volume(self) -> float:
        """Fraction of the unit cube covered by recovered leaves."""
        return float(np.sum(np.prod(self.highs - self.lows, axis=1)))


def _leaf(oracle: Oracle, x: np.ndarray) -> int:
    return int(oracle(x)[0])


def _scan_axis(oracle: Oracle, x: np.ndarray, axis: int,
               eps: float) -> list[tuple[float, float, int]]:
    """Split ``[0, 1]`` along one axis into maximal intervals of equal leaf.

    Each leaf is a convex box, so two points on a line with the same identifier
    have only that identifier between them and need no further refinement.
    """

    def query(t: float) -> int:
        point = x.copy()
        point[axis] = t
        return _leaf(oracle, point)

    cuts: list[tuple[float, int]] = []

    def search(a: float, la: int, b: float, lb: int) -> None:
        if la == lb:
            return
        if b - a <= eps:
            cuts.append((0.5 * (a + b), lb))
            return
        mid = 0.5 * (a + b)
        lm = query(mid)
        search(a, la, mid, lm)
        search(mid, lm, b, lb)

    first, last = query(0.0), query(1.0)
    search(0.0, first, 1.0, last)
    edges = [0.0] + [c for c, _ in cuts] + [1.0]
    labels = [first] + [leaf for _, leaf in cuts]
    return [(edges[i], edges[i + 1], labels[i]) for i in range(len(labels))]


def extract_tree(oracle: Oracle, dim: int, eps: float = 1e-7, seed: int = 0,
                 max_restarts: int = 2000) -> ExtractedTree:
    """Recover every leaf box of a tree whose leaves have unique identifiers.

    Breadth-first search walks from each new leaf along every axis. Leaves that
    no walk touches are found by sampling the uncovered region until the box
    volumes add up to the whole cube.
    """
    rng = np.random.default_rng(seed)
    boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    queue: deque[np.ndarray] = deque([rng.random(dim)])
    restarts = 0
    while True:
        while queue:
            x = queue.popleft()
            leaf = _leaf(oracle, x)
            if leaf in boxes:
                continue
            lo, hi = np.zeros(dim), np.ones(dim)
            for axis in range(dim):
                for a, b, other in _scan_axis(oracle, x, axis, eps):
                    if other == leaf:
                        lo[axis], hi[axis] = a, b
                    elif other not in boxes:
                        neighbour = x.copy()
                        neighbour[axis] = 0.5 * (a + b)
                        queue.append(neighbour)
            boxes[leaf] = (lo, hi)
        ids = np.array(list(boxes))
        tree = ExtractedTree(ids, np.array([boxes[i][0] for i in ids]),
                             np.array([boxes[i][1] for i in ids]))
        if tree.volume > 1.0 - 1e-4 or restarts >= max_restarts:
            return tree
        # Rejection sample an uncovered point without spending oracle queries.
        for _ in range(100):
            pool = rng.random((2000, dim))
            missing = pool[tree.predict(pool) == -1]
            if len(missing):
                queue.append(missing[0])
                break
        else:
            return tree
        restarts += 1

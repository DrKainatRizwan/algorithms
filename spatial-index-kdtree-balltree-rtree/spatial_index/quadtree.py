"""Region quadtree / orthtree (2**d children per node) with best-first kNN."""
from __future__ import annotations

import heapq
import itertools

import numpy as np

from .base import SpatialIndex
from .geometry import KnnHeap, box_min_sq_dist, sq_dists


class _Cell:
    __slots__ = ("lo", "hi", "children", "idx")

    def __init__(self, lo: np.ndarray, hi: np.ndarray) -> None:
        self.lo, self.hi = lo, hi
        self.children: list[_Cell] | None = None
        self.idx: list[int] = []


class QuadTree(SpatialIndex):
    """Space-partitioning orthtree; cells split at their midpoint.

    ``max_depth`` bounds recursion so heavy duplicates cannot loop forever.
    """

    def __init__(self, points: np.ndarray, capacity: int = 16, max_depth: int = 24) -> None:
        super().__init__(points)
        self.capacity = capacity
        self.max_depth = max_depth
        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        hi = np.where(hi > lo, hi, lo + 1.0)
        self.root = _Cell(lo.copy(), hi.copy())
        for i in range(self.n):
            self._insert(self.root, i, 0)

    def _child_index(self, cell: _Cell, p: np.ndarray) -> int:
        mid = (cell.lo + cell.hi) / 2
        code = 0
        for j in range(self.dim):
            if p[j] > mid[j]:
                code |= 1 << j
        return code

    def _split(self, cell: _Cell, depth: int) -> None:
        mid = (cell.lo + cell.hi) / 2
        cell.children = []
        for code in range(1 << self.dim):
            lo, hi = cell.lo.copy(), cell.hi.copy()
            for j in range(self.dim):
                if code >> j & 1:
                    lo[j] = mid[j]
                else:
                    hi[j] = mid[j]
            cell.children.append(_Cell(lo, hi))
        old, cell.idx = cell.idx, []
        for i in old:
            self._insert(cell, i, depth)

    def _insert(self, cell: _Cell, i: int, depth: int) -> None:
        if cell.children is None:
            cell.idx.append(i)
            if len(cell.idx) > self.capacity and depth < self.max_depth:
                self._split(cell, depth)
            return
        self._insert(cell.children[self._child_index(cell, self.points[i])], i, depth + 1)

    def depth(self) -> int:
        def d(c: _Cell) -> int:
            return 1 if c.children is None else 1 + max(d(x) for x in c.children)
        return d(self.root)

    def knn(self, q, k):
        q = self._check_q(q)
        self.stats.reset()
        heap = KnnHeap(min(k, self.n))
        tie = itertools.count()
        pq = [(box_min_sq_dist(q, self.root.lo, self.root.hi), next(tie), self.root)]
        while pq:
            lb, _, cell = heapq.heappop(pq)
            if lb > heap.bound():
                break
            self.stats.nodes_visited += 1
            if cell.children is None:
                if cell.idx:
                    ids = np.array(cell.idx)
                    d2 = sq_dists(self.points[ids], q)
                    self.stats.dist_evals += len(ids)
                    for dd, i in zip(d2, ids):
                        heap.push(float(dd), int(i))
            else:
                for c in cell.children:
                    heapq.heappush(pq, (box_min_sq_dist(q, c.lo, c.hi), next(tie), c))
        return heap.result()

    def radius(self, q, r):
        q = self._check_q(q)
        self.stats.reset()
        r2 = r * r
        out: list[int] = []
        stack = [self.root]
        while stack:
            cell = stack.pop()
            self.stats.nodes_visited += 1
            if box_min_sq_dist(q, cell.lo, cell.hi) > r2:
                continue
            if cell.children is None:
                if cell.idx:
                    ids = np.array(cell.idx)
                    d2 = sq_dists(self.points[ids], q)
                    self.stats.dist_evals += len(ids)
                    out.extend(ids[d2 <= r2].tolist())
            else:
                stack.extend(cell.children)
        return sorted(out)

    def range_query(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.stats.reset()
        out: list[int] = []
        stack = [self.root]
        while stack:
            cell = stack.pop()
            self.stats.nodes_visited += 1
            if np.any(cell.lo > hi) or np.any(cell.hi < lo):
                continue
            if cell.children is None:
                if cell.idx:
                    ids = np.array(cell.idx)
                    p = self.points[ids]
                    self.stats.dist_evals += len(ids)
                    out.extend(ids[np.all((p >= lo) & (p <= hi), axis=1)].tolist())
            else:
                stack.extend(cell.children)
        return sorted(out)

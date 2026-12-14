"""k-d tree with median splits on the widest dimension and bucket leaves."""
from __future__ import annotations

import numpy as np

from .base import SpatialIndex
from .geometry import KnnHeap, box_min_sq_dist, sq_dists


class _Node:
    __slots__ = ("lo", "hi", "axis", "split", "left", "right", "idx")

    def __init__(self) -> None:
        self.axis = -1
        self.split = 0.0
        self.left: _Node | None = None
        self.right: _Node | None = None
        self.idx: np.ndarray | None = None
        self.lo = self.hi = None


class KDTree(SpatialIndex):
    """Static k-d tree; construction is O(n log n), depth O(log n)."""

    def __init__(self, points: np.ndarray, leaf_size: int = 16) -> None:
        super().__init__(points)
        if leaf_size < 1:
            raise ValueError("leaf_size must be >= 1")
        self.leaf_size = leaf_size
        self.root = self._build(np.arange(self.n))

    def _build(self, idx: np.ndarray) -> _Node:
        node = _Node()
        pts = self.points[idx]
        node.lo, node.hi = pts.min(axis=0), pts.max(axis=0)
        spread = node.hi - node.lo
        if len(idx) <= self.leaf_size or spread.max() == 0.0:
            node.idx = idx
            return node
        axis = int(np.argmax(spread))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = len(idx) // 2
        node.axis = axis
        node.split = float(pts[order[mid], axis])
        node.left = self._build(idx[order[:mid]])
        node.right = self._build(idx[order[mid:]])
        return node

    def depth(self) -> int:
        def d(n: _Node) -> int:
            return 1 if n.idx is not None else 1 + max(d(n.left), d(n.right))
        return d(self.root)

    # ------------------------------------------------------------------
    def knn(self, q, k):
        q = self._check_q(q)
        self.stats.reset()
        heap = KnnHeap(min(k, self.n))

        def visit(node: _Node) -> None:
            self.stats.nodes_visited += 1
            if node.idx is not None:
                d2 = sq_dists(self.points[node.idx], q)
                self.stats.dist_evals += len(node.idx)
                for dd, i in zip(d2, node.idx):
                    heap.push(float(dd), int(i))
                return
            near, far = (node.left, node.right) if q[node.axis] < node.split else (node.right, node.left)
            visit(near)
            if box_min_sq_dist(q, far.lo, far.hi) <= heap.bound():
                visit(far)

        visit(self.root)
        return heap.result()

    def radius(self, q, r):
        q = self._check_q(q)
        self.stats.reset()
        out: list[int] = []
        r2 = r * r

        def visit(node: _Node) -> None:
            self.stats.nodes_visited += 1
            if box_min_sq_dist(q, node.lo, node.hi) > r2:
                return
            if node.idx is not None:
                d2 = sq_dists(self.points[node.idx], q)
                self.stats.dist_evals += len(node.idx)
                out.extend(node.idx[d2 <= r2].tolist())
                return
            visit(node.left)
            visit(node.right)

        visit(self.root)
        return sorted(out)

    def range_query(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.stats.reset()
        out: list[int] = []

        def visit(node: _Node) -> None:
            self.stats.nodes_visited += 1
            if np.any(node.lo > hi) or np.any(node.hi < lo):
                return
            if node.idx is not None:
                p = self.points[node.idx]
                self.stats.dist_evals += len(node.idx)
                out.extend(node.idx[np.all((p >= lo) & (p <= hi), axis=1)].tolist())
                return
            visit(node.left)
            visit(node.right)

        visit(self.root)
        return sorted(out)

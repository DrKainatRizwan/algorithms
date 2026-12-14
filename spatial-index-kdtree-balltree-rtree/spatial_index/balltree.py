"""Ball tree: hierarchy of bounding hyperspheres, robust in higher dimensions."""
from __future__ import annotations

import numpy as np

from .base import SpatialIndex
from .geometry import KnnHeap, box_min_sq_dist, sq_dists


class _Ball:
    __slots__ = ("center", "rad", "left", "right", "idx")

    def __init__(self, center: np.ndarray, rad: float) -> None:
        self.center = center
        self.rad = rad
        self.left: _Ball | None = None
        self.right: _Ball | None = None
        self.idx: np.ndarray | None = None


class BallTree(SpatialIndex):
    """Ball tree split by the two-pivot (far-apart points) heuristic."""

    def __init__(self, points: np.ndarray, leaf_size: int = 16) -> None:
        super().__init__(points)
        self.leaf_size = leaf_size
        self.root = self._build(np.arange(self.n))

    def _build(self, idx: np.ndarray) -> _Ball:
        pts = self.points[idx]
        center = pts.mean(axis=0)
        d2 = sq_dists(pts, center)
        node = _Ball(center, float(np.sqrt(d2.max())))
        if len(idx) <= self.leaf_size or node.rad == 0.0:
            node.idx = idx
            return node
        a = pts[int(np.argmax(d2))]
        b = pts[int(np.argmax(sq_dists(pts, a)))]
        side = sq_dists(pts, a) <= sq_dists(pts, b)
        if side.all() or not side.any():  # degenerate: split by median along widest axis
            axis = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
            order = np.argsort(pts[:, axis], kind="stable")
            side = np.zeros(len(idx), dtype=bool)
            side[order[: len(idx) // 2]] = True
        node.left = self._build(idx[side])
        node.right = self._build(idx[~side])
        return node

    @staticmethod
    def _ball_lower(q: np.ndarray, node: _Ball) -> float:
        """Lower bound on squared distance from q to any point in the ball."""
        d = max(float(np.linalg.norm(q - node.center)) - node.rad, 0.0)
        return d * d

    def knn(self, q, k):
        q = self._check_q(q)
        self.stats.reset()
        heap = KnnHeap(min(k, self.n))

        def visit(node: _Ball) -> None:
            self.stats.nodes_visited += 1
            if node.idx is not None:
                d2 = sq_dists(self.points[node.idx], q)
                self.stats.dist_evals += len(node.idx)
                for dd, i in zip(d2, node.idx):
                    heap.push(float(dd), int(i))
                return
            kids = sorted((node.left, node.right), key=lambda c: float(np.linalg.norm(q - c.center)) - c.rad)
            for c in kids:
                if self._ball_lower(q, c) <= heap.bound():
                    visit(c)

        visit(self.root)
        return heap.result()

    def radius(self, q, r):
        q = self._check_q(q)
        self.stats.reset()
        out: list[int] = []
        r2 = r * r

        def visit(node: _Ball) -> None:
            self.stats.nodes_visited += 1
            if self._ball_lower(q, node) > r2:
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

        def visit(node: _Ball) -> None:
            self.stats.nodes_visited += 1
            # ball intersects box iff centre-to-box distance <= radius
            if box_min_sq_dist(node.center, lo, hi) > node.rad * node.rad * (1 + 1e-12):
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

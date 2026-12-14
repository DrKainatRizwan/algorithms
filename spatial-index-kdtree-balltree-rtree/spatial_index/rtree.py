"""R-tree over points: STR bulk loading plus dynamic insertion with quadratic split."""
from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

from .base import SpatialIndex
from .geometry import KnnHeap, box_min_sq_dist, box_volume, sq_dists


class _RNode:
    __slots__ = ("leaf", "items", "lo", "hi")

    def __init__(self, leaf: bool) -> None:
        self.leaf = leaf
        self.items: list = []  # point indices (leaf) or _RNode children
        self.lo = self.hi = None


class RTree(SpatialIndex):
    """R-tree with node capacity ``max_entries``.

    ``RTree(points)`` bulk-loads with Sort-Tile-Recursive packing; ``insert``
    appends a point later using Guttman's least-enlargement descent and
    quadratic split.
    """

    def __init__(self, points: np.ndarray, max_entries: int = 16, bulk: bool = True) -> None:
        super().__init__(points)
        if max_entries < 4:
            raise ValueError("max_entries must be >= 4")
        self.M = max_entries
        self.m = max_entries // 2
        if bulk:
            self.root = self._str_load()
        else:
            self.root = _RNode(True)
            for i in range(self.n):
                self._insert_index(i)

    # ---------------- bounding-box maintenance ----------------
    def _entry_box(self, node: _RNode, item):
        if node.leaf:
            p = self.points[item]
            return p, p
        return item.lo, item.hi

    def _refit(self, node: _RNode) -> None:
        boxes = [self._entry_box(node, it) for it in node.items]
        node.lo = np.min([b[0] for b in boxes], axis=0)
        node.hi = np.max([b[1] for b in boxes], axis=0)

    # ---------------- STR bulk load ----------------
    def _str_groups(self, centers: np.ndarray, ids: np.ndarray) -> list[np.ndarray]:
        """Partition ``ids`` into groups of <= M via Sort-Tile-Recursive."""
        def rec(sub: np.ndarray, axis: int) -> list[np.ndarray]:
            if len(sub) <= self.M:
                return [sub]
            if axis == self.dim - 1:
                order = sub[np.argsort(centers[sub, axis], kind="stable")]
                return [order[i:i + self.M] for i in range(0, len(order), self.M)]
            n_leaves = math.ceil(len(sub) / self.M)
            slabs = math.ceil(n_leaves ** (1.0 / (self.dim - axis)))
            order = sub[np.argsort(centers[sub, axis], kind="stable")]
            size = math.ceil(len(order) / slabs)
            out: list[np.ndarray] = []
            for i in range(0, len(order), size):
                out.extend(rec(order[i:i + size], axis + 1))
            return out
        return rec(ids, 0)

    def _str_load(self) -> _RNode:
        level: list[_RNode] = []
        for grp in self._str_groups(self.points, np.arange(self.n)):
            node = _RNode(True)
            node.items = grp.tolist()
            self._refit(node)
            level.append(node)
        while len(level) > 1:
            centers = np.array([(n.lo + n.hi) / 2 for n in level])
            nxt: list[_RNode] = []
            for grp in self._str_groups(centers, np.arange(len(level))):
                node = _RNode(False)
                node.items = [level[j] for j in grp]
                self._refit(node)
                nxt.append(node)
            level = nxt
        return level[0]

    # ---------------- dynamic insertion ----------------
    def insert(self, p: np.ndarray) -> int:
        """Add a new point and return its index."""
        p = self._check_q(p)
        self.points = np.vstack([self.points, p])
        self.n += 1
        self._insert_index(self.n - 1)
        return self.n - 1

    def _insert_index(self, i: int) -> None:
        split = self._insert_rec(self.root, i)
        if split is not None:
            new_root = _RNode(False)
            new_root.items = [self.root, split]
            self._refit(new_root)
            self.root = new_root

    def _insert_rec(self, node: _RNode, i: int) -> _RNode | None:
        p = self.points[i]
        if node.leaf:
            node.items.append(i)
        else:
            def enlarge(c: _RNode) -> tuple[float, float]:
                lo, hi = np.minimum(c.lo, p), np.maximum(c.hi, p)
                v = box_volume(c.lo, c.hi)
                return box_volume(lo, hi) - v, v
            child = min(node.items, key=enlarge)
            sib = self._insert_rec(child, i)
            if sib is not None:
                node.items.append(sib)
        if len(node.items) > self.M:
            sibling = self._quadratic_split(node)
            return sibling
        self._refit(node)
        return None

    def _quadratic_split(self, node: _RNode) -> _RNode:
        items = node.items
        boxes = [self._entry_box(node, it) for it in items]
        # pick seeds wasting the most area together
        worst, seeds = -math.inf, (0, 1)
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                lo = np.minimum(boxes[a][0], boxes[b][0])
                hi = np.maximum(boxes[a][1], boxes[b][1])
                waste = box_volume(lo, hi) - box_volume(*boxes[a]) - box_volume(*boxes[b])
                if waste > worst:
                    worst, seeds = waste, (a, b)
        groups = [[seeds[0]], [seeds[1]]]
        cover = [list(boxes[seeds[0]]), list(boxes[seeds[1]])]
        remaining = [i for i in range(len(items)) if i not in seeds]
        while remaining:
            for g in (0, 1):  # force minimum fill
                if len(groups[g]) + len(remaining) == self.m:
                    groups[g].extend(remaining)
                    remaining = []
                    break
            if not remaining:
                break
            def cost(i: int, g: int) -> float:
                lo = np.minimum(cover[g][0], boxes[i][0])
                hi = np.maximum(cover[g][1], boxes[i][1])
                return box_volume(lo, hi) - box_volume(*cover[g])
            pick = max(remaining, key=lambda i: abs(cost(i, 0) - cost(i, 1)))
            remaining.remove(pick)
            c0, c1 = cost(pick, 0), cost(pick, 1)
            g = 0 if (c0, len(groups[0])) <= (c1, len(groups[1])) else 1
            groups[g].append(pick)
            cover[g][0] = np.minimum(cover[g][0], boxes[pick][0])
            cover[g][1] = np.maximum(cover[g][1], boxes[pick][1])
        sibling = _RNode(node.leaf)
        node.items = [items[i] for i in groups[0]]
        sibling.items = [items[i] for i in groups[1]]
        self._refit(node)
        self._refit(sibling)
        return sibling

    # ---------------- diagnostics ----------------
    def height(self) -> int:
        h, node = 1, self.root
        while not node.leaf:
            node, h = node.items[0], h + 1
        return h

    def check_invariants(self) -> bool:
        """Verify bounding boxes, fill and uniform leaf depth; return True if sound."""
        depths: set[int] = set()
        seen: list[int] = []

        def rec(node: _RNode, d: int, is_root: bool) -> None:
            if len(node.items) > self.M or (not is_root and len(node.items) < 1):
                raise AssertionError("bad node fill")
            for it in node.items:
                blo, bhi = self._entry_box(node, it)
                if np.any(blo < node.lo - 1e-12) or np.any(bhi > node.hi + 1e-12):
                    raise AssertionError("child escapes parent box")
                if not node.leaf:
                    rec(it, d + 1, False)
            if node.leaf:
                depths.add(d)
                seen.extend(node.items)

        rec(self.root, 0, True)
        if len(depths) != 1:
            raise AssertionError("leaves at different depths")
        if sorted(seen) != list(range(self.n)):
            raise AssertionError("points lost or duplicated")
        return True

    # ---------------- queries ----------------
    def knn(self, q, k):
        q = self._check_q(q)
        self.stats.reset()
        heap = KnnHeap(min(k, self.n))
        tie = itertools.count()
        pq = [(box_min_sq_dist(q, self.root.lo, self.root.hi), next(tie), self.root)]
        while pq:
            lb, _, node = heapq.heappop(pq)
            if lb > heap.bound():
                break
            self.stats.nodes_visited += 1
            if node.leaf:
                ids = np.array(node.items)
                d2 = sq_dists(self.points[ids], q)
                self.stats.dist_evals += len(ids)
                for dd, i in zip(d2, ids):
                    heap.push(float(dd), int(i))
            else:
                for c in node.items:
                    heapq.heappush(pq, (box_min_sq_dist(q, c.lo, c.hi), next(tie), c))
        return heap.result()

    def radius(self, q, r):
        q = self._check_q(q)
        self.stats.reset()
        r2 = r * r
        out: list[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            self.stats.nodes_visited += 1
            if box_min_sq_dist(q, node.lo, node.hi) > r2:
                continue
            if node.leaf:
                ids = np.array(node.items)
                d2 = sq_dists(self.points[ids], q)
                self.stats.dist_evals += len(ids)
                out.extend(ids[d2 <= r2].tolist())
            else:
                stack.extend(node.items)
        return sorted(out)

    def range_query(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        self.stats.reset()
        out: list[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            self.stats.nodes_visited += 1
            if np.any(node.lo > hi) or np.any(node.hi < lo):
                continue
            if node.leaf:
                ids = np.array(node.items)
                p = self.points[ids]
                self.stats.dist_evals += len(ids)
                out.extend(ids[np.all((p >= lo) & (p <= hi), axis=1)].tolist())
            else:
                stack.extend(node.items)
        return sorted(out)

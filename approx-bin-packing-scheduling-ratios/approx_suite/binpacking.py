"""Bin packing heuristics, lower bounds and an exact branch-and-bound solver."""
from __future__ import annotations

import math
from typing import Sequence

Packing = list[list[int]]  # bins hold item indices


class _MaxTree:
    """Segment tree over bins storing residual capacity; supports
    'leftmost bin with residual >= x' in O(log n)."""

    def __init__(self, n: int, cap: float):
        self.size = 1
        while self.size < max(n, 1):
            self.size *= 2
        self.t = [-1.0] * (2 * self.size)
        self.cap = cap
        self.count = 0

    def _set(self, i: int, v: float) -> None:
        i += self.size
        self.t[i] = v
        i //= 2
        while i:
            self.t[i] = max(self.t[2 * i], self.t[2 * i + 1])
            i //= 2

    def open(self) -> int:
        i = self.count
        self.count += 1
        self._set(i, self.cap)
        return i

    def leftmost(self, x: float) -> int:
        if self.t[1] < x - 1e-12:
            return -1
        i = 1
        while i < self.size:
            i = 2 * i if self.t[2 * i] >= x - 1e-12 else 2 * i + 1
        return i - self.size

    def residual(self, i: int) -> float:
        return self.t[i + self.size]

    def use(self, i: int, x: float) -> None:
        self._set(i, self.t[i + self.size] - x)


def _check(items: Sequence[float], capacity: float) -> None:
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if any(s < 0 or s > capacity for s in items):
        raise ValueError("every item must satisfy 0 <= size <= capacity")


def next_fit(items: Sequence[float], capacity: float = 1.0) -> Packing:
    """Next Fit: keep one open bin. Ratio 2. O(n)."""
    _check(items, capacity)
    bins: Packing = []
    room = -1.0
    for i, s in enumerate(items):
        if not bins or s > room + 1e-12:
            bins.append([])
            room = capacity
        bins[-1].append(i)
        room -= s
    return bins


def first_fit(items: Sequence[float], capacity: float = 1.0,
              order: Sequence[int] | None = None) -> Packing:
    """First Fit using a segment tree, O(n log n). Ratio 17/10 asymptotically."""
    _check(items, capacity)
    order = range(len(items)) if order is None else order
    tree = _MaxTree(len(items), capacity)
    bins: Packing = []
    for i in order:
        b = tree.leftmost(items[i])
        if b < 0:
            b = tree.open()
            bins.append([])
        tree.use(b, items[i])
        bins[b].append(i)
    return bins


def best_fit(items: Sequence[float], capacity: float = 1.0,
             order: Sequence[int] | None = None) -> Packing:
    """Best Fit: place in the feasible bin with least residual. O(n * bins)."""
    _check(items, capacity)
    order = range(len(items)) if order is None else order
    bins: Packing = []
    room: list[float] = []
    for i in order:
        s = items[i]
        best, best_r = -1, math.inf
        for b, r in enumerate(room):
            if r >= s - 1e-12 and r - s < best_r:
                best, best_r = b, r - s
        if best < 0:
            bins.append([])
            room.append(capacity)
            best = len(bins) - 1
        bins[best].append(i)
        room[best] -= s
    return bins


def _decreasing(items: Sequence[float]) -> list[int]:
    return sorted(range(len(items)), key=lambda i: (-items[i], i))


def first_fit_decreasing(items: Sequence[float], capacity: float = 1.0) -> Packing:
    """FFD: sort descending then First Fit. Ratio 11/9 OPT + 6/9."""
    return first_fit(items, capacity, _decreasing(items))


def best_fit_decreasing(items: Sequence[float], capacity: float = 1.0) -> Packing:
    """BFD: sort descending then Best Fit."""
    return best_fit(items, capacity, _decreasing(items))


def validate_packing(items: Sequence[float], packing: Packing,
                     capacity: float = 1.0) -> bool:
    """True iff every item appears exactly once and no bin overflows."""
    seen = sorted(i for b in packing for i in b)
    if seen != list(range(len(items))):
        return False
    return all(sum(items[i] for i in b) <= capacity + 1e-9 for b in packing)


def lower_bound_l1(items: Sequence[float], capacity: float = 1.0) -> int:
    """Continuous bound ceil(sum / C)."""
    return math.ceil(sum(items) / capacity - 1e-9)


def lower_bound_l2(items: Sequence[float], capacity: float = 1.0) -> int:
    """Martello-Toth L2 bound, maximised over thresholds alpha in [0, C/2]."""
    best = lower_bound_l1(items, capacity)
    cands = {0.0} | {s for s in items if s <= capacity / 2}
    for a in cands:
        big = [s for s in items if s > capacity - a + 1e-12]      # J1
        mid = [s for s in items if capacity / 2 + 1e-12 < s <= capacity - a + 1e-12]  # J2
        small = [s for s in items if a - 1e-12 <= s <= capacity / 2 + 1e-12]  # J3
        slack = len(mid) * capacity - sum(mid)
        extra = max(0, math.ceil((sum(small) - slack) / capacity - 1e-9))
        best = max(best, len(big) + len(mid) + extra)
    return best


def optimal_bins(items: Sequence[float], capacity: float = 1.0,
                 node_limit: int = 2_000_000) -> int:
    """Exact minimum number of bins by DFS branch-and-bound (small n).

    Items are placed largest first; symmetric bins (equal residual) are
    skipped. Raises RuntimeError if ``node_limit`` is exceeded.
    """
    _check(items, capacity)
    if not items:
        return 0
    xs = sorted(items, reverse=True)
    lb = lower_bound_l2(xs, capacity)
    best = len(first_fit_decreasing(xs, capacity))
    if best == lb:
        return best
    room: list[float] = []
    nodes = 0

    def dfs(k: int) -> None:
        nonlocal best, nodes
        nodes += 1
        if nodes > node_limit:
            raise RuntimeError("node limit exceeded")
        if best == lb:
            return
        if k == len(xs):
            best = min(best, len(room))
            return
        seen: set[float] = set()
        for b in range(len(room)):
            r = round(room[b], 9)
            if r in seen or room[b] < xs[k] - 1e-12:
                continue
            seen.add(r)
            room[b] -= xs[k]
            dfs(k + 1)
            room[b] += xs[k]
        if len(room) + 1 < best:
            room.append(capacity - xs[k])
            dfs(k + 1)
            room.pop()

    dfs(0)
    return best

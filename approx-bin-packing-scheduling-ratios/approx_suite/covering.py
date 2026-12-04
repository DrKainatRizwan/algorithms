"""Vertex cover (2-approximation) and set cover (greedy, H_n-approximation)."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

Edge = tuple[int, int]


def is_vertex_cover(edges: Iterable[Edge], cover: Iterable[int]) -> bool:
    c = set(cover)
    return all(u in c or v in c for u, v in edges)


def vertex_cover_matching(edges: Sequence[Edge]) -> set[int]:
    """Take both endpoints of a greedily built maximal matching. Ratio 2."""
    cover: set[int] = set()
    for u, v in edges:
        if u not in cover and v not in cover:
            cover.update((u, v))
    return cover


def vertex_cover_exact(n: int, edges: Sequence[Edge]) -> set[int]:
    """Smallest vertex cover by increasing-size enumeration (n <= ~20)."""
    for k in range(n + 1):
        for sub in combinations(range(n), k):
            if is_vertex_cover(edges, sub):
                return set(sub)
    return set(range(n))


def set_cover_greedy(universe: Iterable[int], sets: Sequence[Iterable[int]],
                     costs: Sequence[float] | None = None) -> list[int]:
    """Repeatedly pick the set with best cost per newly covered element."""
    sets_ = [set(s) for s in sets]
    costs = [1.0] * len(sets_) if costs is None else list(costs)
    left = set(universe)
    if not left <= set().union(*sets_) if sets_ else left:
        raise ValueError("sets do not cover the universe")
    chosen: list[int] = []
    while left:
        best, best_ratio = -1, float("inf")
        for i, s in enumerate(sets_):
            gain = len(s & left)
            if gain and costs[i] / gain < best_ratio - 1e-15:
                best, best_ratio = i, costs[i] / gain
        chosen.append(best)
        left -= sets_[best]
    return chosen


def set_cover_exact(universe: Iterable[int], sets: Sequence[Iterable[int]],
                    costs: Sequence[float] | None = None) -> float:
    """Minimum total cost cover by subset enumeration (<= ~18 sets)."""
    sets_ = [set(s) for s in sets]
    costs = [1.0] * len(sets_) if costs is None else list(costs)
    u = set(universe)
    best = float("inf")
    for mask in range(1 << len(sets_)):
        cov: set[int] = set()
        c = 0.0
        for i in range(len(sets_)):
            if mask >> i & 1:
                cov |= sets_[i]
                c += costs[i]
        if u <= cov and c < best:
            best = c
    if best == float("inf"):
        raise ValueError("sets do not cover the universe")
    return best

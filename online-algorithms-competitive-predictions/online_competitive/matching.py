"""Online bipartite matching and the AdWords allocation problem.

Offline vertices are known in advance; online vertices arrive one at a time with
their edges and must be matched immediately and irrevocably.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Graph = list[list[int]]  # graph[i] = offline neighbours of online vertex i


def maximum_matching(graph: Graph, n_offline: int) -> int:
    """Offline optimum via augmenting paths (Kuhn's algorithm)."""
    owner = [-1] * n_offline

    def augment(u: int, seen: set[int]) -> bool:
        for v in graph[u]:
            if v in seen:
                continue
            seen.add(v)
            if owner[v] < 0 or augment(owner[v], seen):
                owner[v] = u
                return True
        return False

    return sum(augment(u, set()) for u in range(len(graph)))


def greedy_matching(graph: Graph, rank: Sequence[float]) -> int:
    """Match each arrival to its free neighbour of smallest rank."""
    used: set[int] = set()
    for neighbours in graph:
        free = [v for v in neighbours if v not in used]
        if free:
            used.add(min(free, key=lambda v: rank[v]))
    return len(used)


def ranking(graph: Graph, n_offline: int, rng: np.random.Generator) -> int:
    """RANKING of Karp, Vazirani and Vazirani: one random priority order."""
    return greedy_matching(graph, rng.permutation(n_offline).tolist())


def random_greedy(graph: Graph, rng: np.random.Generator) -> int:
    """Fresh uniform choice among free neighbours at every arrival."""
    used: set[int] = set()
    for neighbours in graph:
        free = [v for v in neighbours if v not in used]
        if free:
            used.add(free[int(rng.integers(len(free)))])
    return len(used)


def _water_level(levels: np.ndarray, supply: float) -> float:
    """Height reached when ``supply`` is poured over unit-capacity columns."""
    ordered = np.sort(levels)
    height = float(ordered[0])
    for i in range(len(ordered)):
        width = i + 1
        ceiling = float(ordered[i + 1]) if i + 1 < len(ordered) else 1.0
        need = (ceiling - height) * width
        if need >= supply:
            return height + supply / width
        supply -= need
        height = ceiling
    return 1.0


def water_filling(graph: Graph, n_offline: int) -> float:
    """Fractional BALANCE: raise the least-filled neighbours together."""
    load = np.zeros(n_offline)
    for neighbours in graph:
        if neighbours:
            idx = np.array(neighbours)
            level = _water_level(load[idx], 1.0)
            load[idx] = np.maximum(load[idx], level)
    return float(load.sum())


def upper_triangular(n: int, rng: np.random.Generator) -> Graph:
    """Hard instance for RANKING: arrival ``i`` sees the suffix ``i..n-1``."""
    labels = rng.permutation(n)
    return [labels[i:].tolist() for i in range(n)]


def greedy_trap(n: int) -> Graph:
    """Instance on which lowest-index greedy matches only half (``n`` even)."""
    half = n // 2
    return [[i, i + half] for i in range(half)] + [[i] for i in range(half)]


def adwords(
    queries: Sequence[dict[int, float]], budgets: Sequence[float], rule: str = "msvv"
) -> float:
    """Allocate queries to budgeted bidders and return the revenue.

    ``rule='greedy'`` takes the highest effective bid.  ``rule='msvv'`` scales
    each bid by ``1 - exp(spent_fraction - 1)``, which is ``(1 - 1/e)``-
    competitive for small bids (Mehta et al., 2007).
    """
    if rule not in ("greedy", "msvv"):
        raise ValueError(f"unknown rule: {rule}")
    spent = [0.0] * len(budgets)
    for bids in queries:
        best, best_score = None, 0.0
        for bidder, bid in sorted(bids.items()):
            score = min(bid, budgets[bidder] - spent[bidder])
            if rule == "msvv":
                score *= 1.0 - math.exp(spent[bidder] / budgets[bidder] - 1.0)
            if score > best_score:
                best, best_score = bidder, score
        if best is not None:
            spent[best] += min(bids[best], budgets[best] - spent[best])
    return sum(spent)


def adwords_triangular(n: int, budget: int) -> tuple[list[dict[int, float]], list[float]]:
    """``n`` phases of unit bids; phase ``i`` interests bidders ``0..n-1-i``.

    The offline optimum gives phase ``i`` to bidder ``n-1-i`` and spends every
    budget.  Greedy breaks ties towards low indices, which is exactly the
    bidders who remain eligible longest, and ends up with half.
    """
    queries = [{j: 1.0 for j in range(n - i)} for i in range(n) for _ in range(budget)]
    return queries, [float(budget)] * n

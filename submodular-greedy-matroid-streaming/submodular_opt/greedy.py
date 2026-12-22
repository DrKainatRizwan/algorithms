"""Greedy maximisation of monotone submodular functions, with certificates."""

from __future__ import annotations

import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .constraints import Matroid
from .objectives import Objective, State

TOL = 1e-12


@dataclass(frozen=True)
class Result:
    """Outcome of an optimiser: the set, its value and the gain queries used."""

    selected: list[int]
    value: float
    queries: int


def _finish(state: State, start: int) -> Result:
    return Result(list(state.selected), float(state.value),
                  state.objective.queries - start)


def greedy(f: Objective, k: int) -> Result:
    """Nemhauser-Wolsey-Fisher greedy under ``|S| <= k`` (``1 - 1/e``)."""
    start, state = f.queries, f.state()
    for _ in range(min(k, f.n)):
        gains = [(state.gain(e), -e) for e in range(f.n) if not state.members[e]]
        best, neg = max(gains)
        if best <= TOL:
            break
        state.add(-neg)
    return _finish(state, start)


def lazy_greedy(f: Objective, k: int) -> Result:
    """Minoux's accelerated greedy.

    Submodularity makes every previously computed gain an upper bound on the
    current one, so only the element on top of a max-heap has to be refreshed.
    The selection equals that of :func:`greedy`, ties included.
    """
    start, state = f.queries, f.state()
    heap = [(-state.gain(e), e) for e in range(f.n)]
    heapq.heapify(heap)
    while heap and len(state.selected) < k:
        _, e = heapq.heappop(heap)
        fresh = (-state.gain(e), e)
        if heap and fresh > heap[0]:
            heapq.heappush(heap, fresh)
            continue
        if -fresh[0] <= TOL:
            break
        state.add(e)
    return _finish(state, start)


def stochastic_greedy(f: Objective, k: int, eps: float = 0.1,
                      seed: int = 0) -> Result:
    """Mirzasoleiman et al.'s "lazier than lazy" greedy.

    Each round scans a random sample of ``(n/k) ln(1/eps)`` elements, giving
    ``1 - 1/e - eps`` in expectation with ``O(n ln(1/eps))`` queries overall.
    """
    if not 0 < eps < 1:
        raise ValueError("eps must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    start, state = f.queries, f.state()
    size = int(np.ceil(f.n / max(k, 1) * np.log(1.0 / eps)))
    for _ in range(min(k, f.n)):
        rest = np.flatnonzero(~state.members)
        sample = rng.choice(rest, size=min(size, len(rest)), replace=False)
        best, neg = max((state.gain(int(e)), -int(e)) for e in sample)
        if best > TOL:
            state.add(-neg)
    return _finish(state, start)


def threshold_greedy(f: Objective, k: int, eps: float = 0.1) -> Result:
    """Badanidiyuru-Vondrak decreasing-threshold greedy (``1 - 1/e - eps``)."""
    if not 0 < eps < 1:
        raise ValueError("eps must lie in (0, 1)")
    start, state = f.queries, f.state()
    top = max(state.gain(e) for e in range(f.n))
    tau = top
    while tau >= eps * top / f.n and tau > TOL and len(state.selected) < k:
        for e in range(f.n):
            if len(state.selected) < k and not state.members[e] \
                    and state.gain(e) >= tau:
                state.add(e)
        tau *= 1.0 - eps
    return _finish(state, start)


def matroid_greedy(f: Objective, matroid: Matroid) -> Result:
    """Greedy over a matroid constraint (``1/2``, Fisher et al. 1978)."""
    start, state = f.queries, f.state()
    candidates = set(range(f.n))
    while candidates:
        # Once an element becomes dependent it stays dependent: drop it.
        candidates = {e for e in candidates if matroid.can_add(state.selected, e)}
        if not candidates:
            break
        best, neg = max((state.gain(e), -e) for e in candidates)
        if best <= TOL:
            break
        state.add(-neg)
        candidates.discard(-neg)
    return _finish(state, start)


def _ratio_fill(state: State, costs: np.ndarray, budget: float) -> None:
    """Extend ``state`` by best gain per unit cost while the budget allows."""
    spent = float(costs[state.selected].sum())
    while True:
        fits = [e for e in range(len(costs))
                if not state.members[e] and spent + costs[e] <= budget + TOL]
        if not fits:
            return
        ratio, neg = max((state.gain(e) / costs[e], -e) for e in fits)
        if ratio <= TOL:
            return
        state.add(-neg)
        spent += costs[-neg]


def knapsack_greedy(f: Objective, costs: Sequence[float], budget: float,
                    seed_size: int = 0) -> Result:
    """Maximise ``f`` subject to ``sum(costs[S]) <= budget``.

    With ``seed_size=0`` this returns the better of the cost-benefit greedy set
    and the best single element (at least ``1 - 1/sqrt(e)``; Khuller et al.,
    Lin and Bilmes).  With ``seed_size=3`` every feasible seed of that size is
    completed greedily, which achieves ``1 - 1/e`` (Sviridenko 2004).
    """
    c = np.asarray(costs, float)
    if np.any(c <= 0):
        raise ValueError("costs must be positive")
    start = f.queries
    best_set: list[int] = []
    best_value = 0.0

    def consider(state: State) -> None:
        nonlocal best_set, best_value
        if state.value > best_value:
            best_set, best_value = list(state.selected), float(state.value)

    for size in range(1, max(seed_size, 1) + 1):
        for seed in combinations(range(f.n), size):
            if c[list(seed)].sum() > budget + TOL:
                continue
            state = f.state()
            for e in seed:
                state.add(e)
            consider(state)
            if size == seed_size:
                _ratio_fill(state, c, budget)
                consider(state)
    plain = f.state()
    _ratio_fill(plain, c, budget)
    consider(plain)
    return Result(best_set, best_value, f.queries - start)


def brute_force(f: Objective, k: int, matroid: Matroid | None = None) -> Result:
    """Exact optimum by enumeration of all sets of size at most ``k``."""
    start = f.queries
    best: tuple[float, list[int]] = (0.0, [])
    for size in range(1, min(k, f.n) + 1):
        for subset in combinations(range(f.n), size):
            if matroid is not None and not matroid.is_independent(subset):
                continue
            value = f.value(subset)
            if value > best[0] + TOL:
                best = (value, list(subset))
    return Result(best[1], best[0], f.queries - start)


def upper_bound(f: Objective, selected: Sequence[int], k: int) -> float:
    """Data-dependent bound on ``max_{|T|<=k} f(T)`` for monotone ``f``.

    For any ``S``, ``f(OPT) <= f(S) + (sum of the k largest gains at S)``.
    It is often far tighter than the worst-case ``f(S) / (1 - 1/e)``.
    """
    if not f.monotone:
        raise ValueError("the bound requires a monotone objective")
    state = f.state()
    for e in selected:
        state.add(e)
    gains = sorted((state.gain(e) for e in range(f.n)), reverse=True)
    return float(state.value + sum(gains[:k]))


def total_curvature(f: Objective) -> float:
    """Total curvature ``c = 1 - min_e f(e | V - e) / f(e)`` of monotone ``f``.

    ``c = 0`` means modular; greedy then is exact, and in general it achieves
    ``(1 - exp(-c)) / c`` (Conforti and Cornuejols 1984).
    """
    full = f.value(range(f.n))
    ratios = []
    for e in range(f.n):
        single = f.value([e])
        if single > TOL:
            ratios.append((full - f.value(x for x in range(f.n) if x != e)) / single)
    return float(np.clip(1.0 - min(ratios, default=1.0), 0.0, 1.0))

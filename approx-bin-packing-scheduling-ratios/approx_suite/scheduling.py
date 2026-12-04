"""Makespan minimisation on identical parallel machines (P || Cmax)."""
from __future__ import annotations

import heapq
from typing import Sequence

from .binpacking import first_fit_decreasing

Assignment = list[list[int]]  # machine -> job indices


def makespan(jobs: Sequence[float], assignment: Assignment) -> float:
    """Maximum machine load of an assignment."""
    return max((sum(jobs[j] for j in m) for m in assignment), default=0.0)


def scheduling_lower_bound(jobs: Sequence[float], m: int) -> float:
    """max(average load, longest job, p_m + p_{m+1} of sorted jobs)."""
    if not jobs:
        return 0.0
    s = sorted(jobs, reverse=True)
    lb = max(sum(s) / m, s[0])
    if len(s) > m:
        lb = max(lb, s[m - 1] + s[m])
    return lb


def list_scheduling(jobs: Sequence[float], m: int,
                    order: Sequence[int] | None = None) -> Assignment:
    """Graham's list scheduling: next job to the least loaded machine.
    Ratio 2 - 1/m. O(n log m)."""
    if m < 1:
        raise ValueError("need at least one machine")
    order = range(len(jobs)) if order is None else order
    heap = [(0.0, k) for k in range(m)]
    heapq.heapify(heap)
    out: Assignment = [[] for _ in range(m)]
    for j in order:
        load, k = heapq.heappop(heap)
        out[k].append(j)
        heapq.heappush(heap, (load + jobs[j], k))
    return out


def lpt(jobs: Sequence[float], m: int) -> Assignment:
    """Longest Processing Time first. Ratio 4/3 - 1/(3m)."""
    order = sorted(range(len(jobs)), key=lambda j: (-jobs[j], j))
    return list_scheduling(jobs, m, order)


def multifit(jobs: Sequence[float], m: int, iterations: int = 20) -> Assignment:
    """MULTIFIT (Coffman-Garey-Johnson): binary search the capacity for which
    FFD packs the jobs into at most m bins. Ratio 13/11 (+2^-k)."""
    if m < 1:
        raise ValueError("need at least one machine")
    if not jobs:
        return [[] for _ in range(m)]
    lo = max(sum(jobs) / m, max(jobs))
    hi = max(2 * sum(jobs) / m, max(jobs))
    best = None
    for _ in range(iterations):
        mid = (lo + hi) / 2
        packing = first_fit_decreasing(jobs, mid)
        if len(packing) <= m:
            best, hi = packing, mid
        else:
            lo = mid
    if best is None:
        best = first_fit_decreasing(jobs, hi)
    if len(best) > m:  # numerical fallback
        return lpt(jobs, m)
    out = [list(b) for b in best] + [[] for _ in range(m - len(best))]
    # never return something worse than LPT
    alt = lpt(jobs, m)
    return out if makespan(jobs, out) <= makespan(jobs, alt) else alt


def optimal_makespan(jobs: Sequence[float], m: int,
                     node_limit: int = 2_000_000) -> float:
    """Exact optimum by branch-and-bound (small instances)."""
    if m < 1:
        raise ValueError("need at least one machine")
    if not jobs:
        return 0.0
    xs = sorted(jobs, reverse=True)
    lb = scheduling_lower_bound(xs, m)
    best = makespan(xs, lpt(xs, m))
    if best <= lb + 1e-12:
        return best
    loads = [0.0] * m
    nodes = 0

    def dfs(k: int) -> None:
        nonlocal best, nodes
        nodes += 1
        if nodes > node_limit:
            raise RuntimeError("node limit exceeded")
        if best <= lb + 1e-12:
            return
        if k == len(xs):
            best = min(best, max(loads))
            return
        seen: set[float] = set()
        for i in range(m):
            key = round(loads[i], 9)
            if key in seen or loads[i] + xs[k] >= best - 1e-12:
                continue
            seen.add(key)
            loads[i] += xs[k]
            dfs(k + 1)
            loads[i] -= xs[k]

    dfs(0)
    return best

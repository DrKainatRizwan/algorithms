"""0/1 knapsack: exact DP, greedy 1/2-approximation and the Ibarra-Kim FPTAS."""
from __future__ import annotations

from typing import Sequence


def _check(values: Sequence[float], weights: Sequence[int], cap: int) -> None:
    if len(values) != len(weights):
        raise ValueError("values and weights differ in length")
    if cap < 0 or any(w < 0 for w in weights):
        raise ValueError("weights and capacity must be non-negative")


def knapsack_exact(values: Sequence[int], weights: Sequence[int],
                   cap: int) -> tuple[int, list[int]]:
    """Weight-indexed DP, O(n * cap). Returns (value, chosen indices)."""
    _check(values, weights, cap)
    n = len(values)
    table = [[0] * (cap + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        v, w = values[i - 1], weights[i - 1]
        prev, cur = table[i - 1], table[i]
        for c in range(cap + 1):
            cur[c] = prev[c]
            if w <= c and prev[c - w] + v > cur[c]:
                cur[c] = prev[c - w] + v
    chosen, c = [], cap
    for i in range(n, 0, -1):
        if table[i][c] != table[i - 1][c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    return table[n][cap], sorted(chosen)


def knapsack_greedy(values: Sequence[float], weights: Sequence[int],
                    cap: int) -> tuple[float, list[int]]:
    """Density greedy compared with the best single item: ratio 1/2."""
    _check(values, weights, cap)
    order = sorted(range(len(values)),
                   key=lambda i: (-(values[i] / weights[i]) if weights[i] else -float("inf"), i))
    total, w_used, chosen = 0.0, 0, []
    for i in order:
        if w_used + weights[i] <= cap:
            w_used += weights[i]
            total += values[i]
            chosen.append(i)
    singles = [i for i in range(len(values)) if weights[i] <= cap]
    if singles:
        top = max(singles, key=lambda i: values[i])
        if values[top] > total:
            return values[top], [top]
    return total, sorted(chosen)


def knapsack_fptas(values: Sequence[int], weights: Sequence[int], cap: int,
                   eps: float) -> tuple[int, list[int]]:
    """FPTAS: scale values by K = eps * vmax / n and run the value-indexed DP.

    Guarantees value >= (1 - eps) * OPT; time O(n^3 / eps).
    """
    _check(values, weights, cap)
    if not 0 < eps < 1:
        raise ValueError("eps must lie in (0, 1)")
    idx = [i for i in range(len(values)) if weights[i] <= cap]
    if not idx or max(values[i] for i in idx) == 0:
        return 0, []
    n = len(idx)
    vmax = max(values[i] for i in idx)
    K = eps * vmax / n
    sv = {i: int(values[i] // K) for i in idx}
    top = sum(sv.values())
    INF = float("inf")
    # minw[p] = min weight reaching scaled profit p; keep choice sets by parent pointers
    minw = [INF] * (top + 1)
    minw[0] = 0
    take = [[False] * (top + 1) for _ in range(n)]
    for k, i in enumerate(idx):
        p_i, w_i = sv[i], weights[i]
        for p in range(top, p_i - 1, -1):
            cand = minw[p - p_i] + w_i
            if cand < minw[p]:
                minw[p] = cand
                take[k][p] = True
    best_p = max(p for p in range(top + 1) if minw[p] <= cap)
    chosen, p = [], best_p
    for k in range(n - 1, -1, -1):
        if take[k][p]:
            chosen.append(idx[k])
            p -= sv[idx[k]]
    chosen.sort()
    return sum(values[i] for i in chosen), chosen

"""Knapsack oracles used as pricing and Lagrangian subproblems."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def bounded_knapsack(
    values: Sequence[float],
    weights: Sequence[int],
    capacity: int,
    bounds: Sequence[int] | None = None,
) -> tuple[float, np.ndarray]:
    """Maximise ``values @ x`` with ``weights @ x <= capacity``, ``0 <= x <= bounds``.

    Each bounded item is split into ``1, 2, 4, ...`` bundles, giving a 0/1
    problem solved by dynamic programming in ``O(capacity * sum(log bound))``.
    Omitting ``bounds`` means every item may be taken at most once.
    """
    n = len(values)
    bounds = [1] * n if bounds is None else list(bounds)
    bundles: list[tuple[int, int]] = []
    for i in range(n):
        if values[i] <= 1e-12:
            continue
        if weights[i] <= 0:
            raise ValueError("weights must be positive integers")
        left, size = min(bounds[i], capacity // weights[i]), 1
        while left > 0:
            take = min(size, left)
            bundles.append((i, take))
            left -= take
            size *= 2

    table = np.zeros(capacity + 1)
    chosen = np.zeros((len(bundles), capacity + 1), dtype=bool)
    for k, (i, mult) in enumerate(bundles):
        w, v = weights[i] * mult, values[i] * mult
        candidate = table[: capacity + 1 - w] + v
        better = candidate > table[w:] + 1e-12
        chosen[k, w:] = better
        table[w:] = np.where(better, candidate, table[w:])

    x = np.zeros(n, dtype=int)
    room = capacity
    for k in range(len(bundles) - 1, -1, -1):
        if chosen[k, room]:
            i, mult = bundles[k]
            x[i] += mult
            room -= weights[i] * mult
    return float(table[capacity]), x


def conflict_knapsack(
    values: Sequence[float],
    weights: Sequence[int],
    capacity: int,
    conflicts: Sequence[set[int]],
) -> tuple[float, list[int]]:
    """0/1 knapsack in which conflicting items cannot be packed together.

    Depth-first branch-and-bound over items in value-density order, pruned with
    the fractional (Dantzig) bound that ignores the conflicts.
    """
    order = sorted((i for i in range(len(values)) if values[i] > 1e-12),
                   key=lambda i: -values[i] / weights[i])
    best_value = 0.0
    best_set: list[int] = []
    taken: list[int] = []

    def bound(pos: int, room: int, blocked: set[int]) -> float:
        total = 0.0
        for i in order[pos:]:
            if i in blocked:
                continue
            if weights[i] > room:
                return total + values[i] * room / weights[i]
            room -= weights[i]
            total += values[i]
        return total

    def search(pos: int, room: int, value: float, blocked: set[int]) -> None:
        nonlocal best_value, best_set
        if value > best_value + 1e-12:
            best_value, best_set = value, list(taken)
        if pos == len(order) or value + bound(pos, room, blocked) <= best_value + 1e-12:
            return
        i = order[pos]
        if i not in blocked and weights[i] <= room:
            taken.append(i)
            search(pos + 1, room - weights[i], value + values[i], blocked | conflicts[i])
            taken.pop()
        search(pos + 1, room, value, blocked)

    search(0, capacity, 0.0, set())
    return best_value, sorted(best_set)

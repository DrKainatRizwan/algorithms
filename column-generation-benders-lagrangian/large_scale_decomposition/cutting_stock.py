"""Column generation for cutting stock and branch-and-price for bin packing."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .knapsack import bounded_knapsack, conflict_knapsack
from .simplex import solve_lp


@dataclass
class ColumnGenerationResult:
    """Final restricted master of a cutting-stock column generation."""

    lp_value: float
    lower_bound: float
    patterns: np.ndarray
    usage: np.ndarray
    duals: np.ndarray
    iterations: int
    history: list[tuple[float, float]] = field(default_factory=list)


def cutting_stock_lp(
    widths: Sequence[int],
    demand: Sequence[int],
    roll: int,
    smoothing: float = 0.0,
    max_iter: int = 1000,
) -> ColumnGenerationResult:
    """Solve the Gilmore-Gomory LP relaxation of one-dimensional cutting stock.

    ``smoothing`` in ``[0, 1)`` enables Wentges dual smoothing: the pricing
    problem is solved at a convex combination of the best duals seen so far and
    the current master duals, falling back to the master duals on a mis-price.
    Every pricing call yields the valid Lagrangian (Farley) bound
    ``demand @ pi / max(1, z(pi))``.
    """
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("smoothing must lie in [0, 1)")
    if any(w <= 0 or w > roll for w in widths):
        raise ValueError("every width must lie in (0, roll]")
    n = len(widths)
    d = np.asarray(demand, dtype=float)
    bounds = [min(int(math.ceil(dem)), roll // w) for w, dem in zip(widths, demand)]
    columns = [np.eye(n)[i] * max(1, bounds[i]) for i in range(n)]
    best_bound, centre = 0.0, np.zeros(n)
    history: list[tuple[float, float]] = []

    for iteration in range(1, max_iter + 1):
        a = np.column_stack(columns)
        master = solve_lp(np.ones(len(columns)), a, d, ">=")
        pi_out = np.maximum(master.duals, 0.0)
        alpha = smoothing if best_bound > 0 else 0.0
        while True:
            pi = alpha * centre + (1 - alpha) * pi_out
            value, pattern = bounded_knapsack(pi, widths, roll, bounds)
            bound = float(d @ pi) / max(1.0, value)
            if bound > best_bound:
                best_bound, centre = bound, pi
            improving = pi_out @ pattern > 1.0 + 1e-8
            if improving or alpha == 0.0:
                break
            alpha = 0.0  # mis-price: retry at the true master duals
        history.append((master.objective, best_bound))
        if not improving or master.objective - best_bound <= 1e-7:
            return ColumnGenerationResult(
                master.objective, best_bound, a.T.astype(int), master.x,
                pi_out, iteration, history)
        columns.append(pattern.astype(float))
    raise RuntimeError("column generation did not converge")


def first_fit_decreasing(sizes: Sequence[int], capacity: int) -> list[list[int]]:
    """Pack item indices into bins with the first-fit-decreasing heuristic."""
    bins: list[list[int]] = []
    room: list[int] = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        for k, space in enumerate(room):
            if sizes[i] <= space:
                bins[k].append(i)
                room[k] -= sizes[i]
                break
        else:
            bins.append([i])
            room.append(capacity - sizes[i])
    return bins


def round_cutting_plan(
    result: ColumnGenerationResult, widths: Sequence[int], demand: Sequence[int], roll: int
) -> list[np.ndarray]:
    """Integral plan: round the LP usage down, then pack the residual demand by FFD."""
    plan: list[np.ndarray] = []
    for pattern, use in zip(result.patterns, result.usage):
        plan += [pattern.copy() for _ in range(int(math.floor(use + 1e-7)))]
    covered = sum(plan, np.zeros(len(widths), dtype=int))
    leftovers = [i for i in range(len(widths))
                 for _ in range(max(0, int(demand[i] - covered[i])))]
    for packed in first_fit_decreasing([widths[i] for i in leftovers], roll):
        pattern = np.zeros(len(widths), dtype=int)
        for k in packed:
            pattern[leftovers[k]] += 1
        plan.append(pattern)
    return plan


@dataclass
class BinPackingResult:
    """Optimal packing together with search statistics."""

    bins: list[list[int]]
    root_bound: float
    nodes: int
    columns: int


Pair = tuple[int, int]


def _merge(n: int, together: Sequence[Pair]) -> list[list[int]]:
    """Union-find the 'together' decisions into groups of original items."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in together:
        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _solve_node(
    sizes: Sequence[int], capacity: int, together: list[Pair], apart: list[Pair],
    pool: set[frozenset[int]],
) -> tuple[float, list[frozenset[int]], np.ndarray] | None:
    """Column generation on one branch-and-price node; ``None`` if infeasible."""
    groups = _merge(len(sizes), together)
    weight = [sum(sizes[i] for i in g) for g in groups]
    if max(weight) > capacity:
        return None
    owner = {i: k for k, g in enumerate(groups) for i in g}
    conflicts: list[set[int]] = [set() for _ in groups]
    for i, j in apart:
        a, b = owner[i], owner[j]
        if a == b:
            return None
        conflicts[a].add(b)
        conflicts[b].add(a)

    columns: list[frozenset[int]] = [frozenset([k]) for k in range(len(groups))]
    for bin_ in sorted(pool, key=sorted):
        ids = frozenset(owner[i] for i in bin_)
        compatible = all(set(groups[k]) <= bin_ for k in ids)
        if compatible and not any(conflicts[k] & ids for k in ids):
            columns.append(ids)
    columns = list(dict.fromkeys(columns))

    while True:
        a_mat = np.array([[float(k in col) for col in columns] for k in range(len(groups))])
        master = solve_lp(np.ones(len(columns)), a_mat, np.ones(len(groups)), ">=")
        value, chosen = conflict_knapsack(
            np.maximum(master.duals, 0.0), weight, capacity, conflicts)
        new = frozenset(chosen)
        if value <= 1.0 + 1e-8 or new in columns:
            break
        columns.append(new)
    expanded = [frozenset(i for k in col for i in groups[k]) for col in columns]
    pool.update(expanded)
    return master.objective, expanded, master.x


def branch_and_price(
    sizes: Sequence[int], capacity: int, max_nodes: int = 2000
) -> BinPackingResult:
    """Solve bin packing exactly with Ryan-Foster branching.

    If the master solution is fractional there is a pair of items ``(i, j)``
    that share a bin with total weight strictly between zero and one; one child
    forces them together and the other forbids it.  Both decisions keep the
    pricing problem a knapsack (with merged items and conflicts).
    """
    if any(s <= 0 or s > capacity for s in sizes):
        raise ValueError("every size must lie in (0, capacity]")
    n = len(sizes)
    incumbent = first_fit_decreasing(sizes, capacity)
    pool = {frozenset(b) for b in incumbent}
    stack: list[tuple[list[Pair], list[Pair]]] = [([], [])]
    nodes, root_bound = 0, 0.0
    while stack:
        together, apart = stack.pop()
        if nodes >= max_nodes:
            raise RuntimeError("branch-and-price node limit reached")
        nodes += 1
        solved = _solve_node(sizes, capacity, together, apart, pool)
        if solved is None:
            continue
        value, columns, usage = solved
        if nodes == 1:
            root_bound = value
        if math.ceil(value - 1e-6) >= len(incumbent):
            continue
        share = np.zeros((n, n))
        for col, use in zip(columns, usage):
            members = sorted(col)
            for p, i in enumerate(members):
                for j in members[p + 1:]:
                    share[i, j] += use
        score = np.minimum(share, 1.0 - share)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[i, j] <= 1e-6:
            # No fractional pair: the support columns form an integral packing.
            seen: set[int] = set()
            packing = []
            for col, use in zip(columns, usage):
                fresh = sorted(col - seen)
                if use > 1e-6 and fresh:
                    packing.append(fresh)
                    seen |= col
            if len(seen) == n and len(packing) < len(incumbent):
                incumbent = packing
            continue
        pair = (int(i), int(j))
        stack.append((together, apart + [pair]))
        stack.append((together + [pair], apart))  # explored first
    return BinPackingResult(incumbent, root_bound, nodes, len(pool))

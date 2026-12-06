"""Elimination orderings and variable elimination (sum-product and MAP)."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .factors import Factor, multiply_all
from .model import DiscreteModel


def elimination_order(adj: Mapping[int, set[int]], heuristic: str = "min_fill",
                      keep: Sequence[int] = ()) -> tuple[list[int], int]:
    """Greedy elimination order and induced width.

    ``heuristic`` is ``"min_fill"`` or ``"min_degree"``. Variables in
    ``keep`` are eliminated last. Ties break on the smaller variable id so
    the result is deterministic. Returns ``(order, width)`` where width is
    the largest neighbour set encountered (treewidth upper bound).
    """
    g = {v: set(n) for v, n in adj.items()}
    keep_set = set(keep)
    order: list[int] = []
    width = 0

    def fill(v: int) -> int:
        nb = list(g[v])
        return sum(1 for i in range(len(nb)) for j in range(i + 1, len(nb)) if nb[j] not in g[nb[i]])

    while len(order) < len(adj) - len(keep_set):
        cands = [v for v in g if v not in keep_set]
        if heuristic == "min_fill":
            key = lambda v: (fill(v), len(g[v]), v)
        elif heuristic == "min_degree":
            key = lambda v: (len(g[v]), v)
        else:
            raise ValueError(f"unknown heuristic {heuristic}")
        v = min(cands, key=key)
        nb = g[v]
        width = max(width, len(nb))
        for a in nb:
            g[a].discard(v)
            g[a].update(nb - {a})
        del g[v]
        order.append(v)
    order.extend(sorted(keep_set))
    return order, width


def treewidth_upper_bound(model: DiscreteModel, heuristic: str = "min_fill") -> int:
    """Induced width of the greedy ordering (an upper bound on treewidth)."""
    return elimination_order(model.neighbours(), heuristic)[1]


def variable_elimination(model: DiscreteModel, query: Sequence[int],
                         evidence: Mapping[int, int] | None = None,
                         heuristic: str = "min_fill") -> Factor:
    """Exact normalised marginal over ``query`` given ``evidence``."""
    evidence = dict(evidence or {})
    m = model.with_evidence(evidence)
    query = [q for q in query if q not in evidence]
    factors = [f for f in m.factors]
    order, _ = elimination_order(m.neighbours(), heuristic, keep=query)
    for v in order:
        if v in query:
            continue
        touching = [f for f in factors if v in f.vars]
        factors = [f for f in factors if v not in f.vars]
        if touching:
            factors.append(multiply_all(touching).marginalize([v]))
    result = multiply_all(factors)
    # attach any query variable not mentioned by a factor (uniform)
    return result.normalize()


def partition_function(model: DiscreteModel, heuristic: str = "min_fill") -> float:
    """Exact ``Z`` by eliminating every variable."""
    return variable_elimination_unnormalised(model, heuristic)


def variable_elimination_unnormalised(model: DiscreteModel, heuristic: str = "min_fill") -> float:
    order, _ = elimination_order(model.neighbours(), heuristic)
    factors = list(model.factors)
    z = 1.0
    for v in order:
        touching = [f for f in factors if v in f.vars]
        factors = [f for f in factors if v not in f.vars]
        if touching:
            factors.append(multiply_all(touching).marginalize([v]))
        else:                       # free variable: contributes its cardinality
            z *= model.cards[v]
    for f in factors:
        z *= f.total()
    return z


def map_elimination(model: DiscreteModel, evidence: Mapping[int, int] | None = None,
                    heuristic: str = "min_fill") -> tuple[dict[int, int], float]:
    """Exact MAP by max-product elimination with back-tracking.

    Returns the assignment (including evidence) and its unnormalised value.
    """
    evidence = dict(evidence or {})
    m = model.with_evidence(evidence)
    order, _ = elimination_order(m.neighbours(), heuristic)
    factors = list(m.factors)
    trace: list[tuple[int, Factor]] = []
    value = 1.0
    for v in order:
        touching = [f for f in factors if v in f.vars]
        factors = [f for f in factors if v not in f.vars]
        psi = multiply_all(touching) if touching else Factor([v], np.ones(m.cards[v]))
        if v not in psi.vars:
            psi = psi.product(Factor([v], np.ones(m.cards[v])))
        trace.append((v, psi))
        factors.append(psi.maximize([v]))
    for f in factors:
        value *= float(f.table)
    assignment: dict[int, int] = {}
    for v, psi in reversed(trace):
        sub = psi.reduce({u: assignment[u] for u in psi.vars if u in assignment})
        assignment[v] = int(np.argmax(sub.table))
    assignment.update(evidence)
    return assignment, value

"""Successive shortest paths with Johnson potentials (primal-dual flavour)."""
from __future__ import annotations

from .problem import FlowResult, MinCostFlowProblem
from .residual import (INF, augment, bellman_ford, build_residual, dijkstra,
                       find_negative_cycle, min_on_path)


def solve(problem: MinCostFlowProblem) -> FlowResult:
    """Route the total supply along repeated cheapest augmenting paths.

    Negative arc costs are allowed as long as the network has no negative
    cycle (``ValueError`` otherwise); initial potentials come from
    Bellman-Ford and every later round uses Dijkstra on reduced costs.
    Complexity: O(F * m log n) with F the total supply.
    """
    res, s, t = build_residual(problem)
    if find_negative_cycle(res) is not None:
        raise ValueError("negative cycle: successive shortest paths not applicable")
    pot: list[float] = [0 if d == INF else d for d in bellman_ford(res, s)]
    need = problem.total_supply
    sent = 0
    rounds = 0
    while sent < need:
        dist, pred = dijkstra(res, s, pot)
        if dist[t] == INF:
            return FlowResult("ssp", False, iterations=rounds)
        for v in range(res.n):
            if dist[v] < INF:
                pot[v] += dist[v]
        delta = min(min_on_path(res, pred, s, t), need - sent)
        augment(res, pred, s, t, delta)
        sent += delta
        rounds += 1
    flow = [res.flow_on(2 * i) for i in range(len(problem.arcs))]
    return FlowResult("ssp", True, problem.cost_of(flow), flow, rounds)

"""Cycle-canceling: start from any feasible flow, cancel negative cycles."""
from __future__ import annotations

from .problem import FlowResult, MinCostFlowProblem
from .residual import (build_residual, find_negative_cycle, max_flow_bfs,
                       min_mean_cycle)


def solve(problem: MinCostFlowProblem, rule: str = "bellman") -> FlowResult:
    """Min-cost flow by canceling negative residual cycles.

    ``rule="bellman"`` cancels whichever negative cycle Bellman-Ford finds
    (pseudo-polynomial); ``rule="min_mean"`` always cancels a minimum-mean
    cycle found with Karp's algorithm (Goldberg-Tarjan, strongly polynomial
    O(n m^2 log(n C)) cancellations bound).
    """
    if rule not in ("bellman", "min_mean"):
        raise ValueError(f"unknown rule {rule!r}")
    res, s, t = build_residual(problem)
    if max_flow_bfs(res, s, t) < problem.total_supply:
        return FlowResult(f"cycle-canceling[{rule}]", False)
    cancelled = 0
    while True:
        cycle = None
        if rule == "min_mean":
            found = min_mean_cycle(res)
            if found is not None and found[0] < 0:
                cycle = found[1]
        else:
            cycle = find_negative_cycle(res)
        if cycle is None:
            break
        delta = min(res.cap[e] for e in cycle)
        for e in cycle:
            res.push(e, delta)
        cancelled += 1
    flow = [res.flow_on(2 * i) for i in range(len(problem.arcs))]
    return FlowResult(f"cycle-canceling[{rule}]", True, problem.cost_of(flow), flow, cancelled)

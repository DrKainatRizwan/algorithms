"""Problem builders, random generators and brute-force oracles."""
from __future__ import annotations

import itertools
import random

from .problem import MinCostFlowProblem
from .residual import Residual, max_flow_bfs


def assignment_problem(cost: list[list[int]]) -> MinCostFlowProblem:
    """Square assignment: workers ``0..n-1`` to jobs ``n..2n-1``, unit arcs."""
    n = len(cost)
    p = MinCostFlowProblem(2 * n)
    for i in range(n):
        p.set_supply(i, 1)
        p.set_supply(n + i, -1)
        for j in range(n):
            p.add_arc(i, n + j, 1, cost[i][j])
    return p


def assignment_from_flow(flow: list[int], n: int) -> list[int]:
    """Decode a flow on :func:`assignment_problem` into ``job[worker]``."""
    job = [-1] * n
    for k, f in enumerate(flow):
        if f:
            job[k // n] = k % n
    return job


def transportation_problem(supply: list[int], demand: list[int],
                           cost: list[list[int]]) -> MinCostFlowProblem:
    """Balanced transportation problem with uncapacitated shipping lanes."""
    if sum(supply) != sum(demand):
        raise ValueError("supply and demand must balance")
    ns = len(supply)
    p = MinCostFlowProblem(ns + len(demand))
    for i, b in enumerate(supply):
        p.set_supply(i, b)
    for j, d in enumerate(demand):
        p.set_supply(ns + j, -d)
    for i in range(ns):
        for j in range(len(demand)):
            p.add_arc(i, ns + j, None, cost[i][j])
    return p


def min_cost_max_flow(n: int, arcs: list[tuple[int, int, int, int]], source: int,
                      sink: int) -> tuple[int, int, list[int]]:
    """Maximum ``source -> sink`` flow of minimum cost.

    ``arcs`` are ``(u, v, cap, cost)`` tuples.  Returns ``(value, cost, flow)``.
    """
    from . import network_simplex

    graph = Residual(n)
    for u, v, c, _ in arcs:
        graph.add_edge(u, v, c, 0)
    value = max_flow_bfs(graph, source, sink)
    q = MinCostFlowProblem(n)
    for u, v, c, w in arcs:
        q.add_arc(u, v, c, w)
    q.set_supply(source, value)
    q.set_supply(sink, -value)
    result = network_simplex.solve(q)
    return value, result.cost, result.flow


def random_dag_problem(seed: int, n: int = 12, density: float = 0.35,
                       max_cap: int = 6, cost_range: tuple[int, int] = (-5, 20)
                       ) -> MinCostFlowProblem:
    """Feasible acyclic instance with negative costs (hence no negative cycles).

    Feasibility is guaranteed by deriving supplies from a random flow.
    """
    rng = random.Random(seed)
    p = MinCostFlowProblem(n)
    flows = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < density:
                cap = rng.randint(1, max_cap)
                p.add_arc(u, v, cap, rng.randint(*cost_range))
                flows.append(rng.randint(0, cap))
    _impose_supplies(p, flows)
    return p


def random_cyclic_problem(seed: int, n: int = 12, m: int = 40, max_cap: int = 6,
                          max_cost: int = 20) -> MinCostFlowProblem:
    """Feasible instance on a general digraph with non-negative costs."""
    rng = random.Random(seed)
    p = MinCostFlowProblem(n)
    flows = []
    for _ in range(m):
        u, v = rng.sample(range(n), 2)
        cap = rng.randint(1, max_cap)
        p.add_arc(u, v, cap, rng.randint(0, max_cost))
        flows.append(rng.randint(0, cap))
    _impose_supplies(p, flows)
    return p


def _impose_supplies(p: MinCostFlowProblem, flows: list[int]) -> None:
    for f, a in zip(flows, p.arcs):
        p.supply[a.tail] += f
        p.supply[a.head] -= f


def brute_force_assignment(cost: list[list[int]]) -> int:
    """Optimal assignment cost by enumerating all permutations."""
    n = len(cost)
    return min(sum(cost[i][j] for i, j in enumerate(perm))
               for perm in itertools.permutations(range(n)))


def brute_force_flow(problem: MinCostFlowProblem) -> int | None:
    """Exhaustive minimum cost over all integral flows (tiny instances only).

    Returns ``None`` when infeasible.
    """
    ranges = [range(problem.capacity(i) + 1) for i in range(len(problem.arcs))]
    best = None
    for flow in itertools.product(*ranges):
        f = list(flow)
        if problem.check_flow(f):
            c = problem.cost_of(f)
            if best is None or c < best:
                best = c
    return best

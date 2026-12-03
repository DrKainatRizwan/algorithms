"""Primal network simplex on a strongly feasible spanning tree."""
from __future__ import annotations

from .problem import FlowResult, MinCostFlowProblem

LOWER, TREE, UPPER = 1, 0, -1


def solve(problem: MinCostFlowProblem, pivot_rule: str = "dantzig",
          max_iter: int = 1_000_000) -> FlowResult:
    """Solve by network simplex using an artificial root and big-M arcs.

    The basis is a spanning tree over the nodes plus an artificial root.  Each
    pivot adds a non-tree arc with attractive reduced cost, pushes flow around
    the unique cycle it closes and removes a blocking arc.  Ties for the
    leaving arc follow the "last blocking arc" rule, which keeps every tree
    strongly feasible and therefore rules out cycling.

    ``pivot_rule`` is ``"dantzig"`` (most violated arc) or ``"first"``
    (cyclic first-eligible scan).  Potentials are recomputed in O(n) per pivot.
    """
    if pivot_rule not in ("dantzig", "first"):
        raise ValueError(f"unknown pivot rule {pivot_rule!r}")
    problem.validate()
    n, m = problem.n, len(problem.arcs)
    root = n
    tail = [a.tail for a in problem.arcs] + [0] * n
    head = [a.head for a in problem.arcs] + [0] * n
    cap = [problem.capacity(i) for i in range(m)] + [0] * n
    cost = [a.cost for a in problem.arcs] + [0] * n
    big = (max((abs(c) for c in cost[:m]), default=0) + 1) * (n + 1)
    inf_cap = problem.total_supply + 1
    flow = [0] * (m + n)
    state = [LOWER] * m + [TREE] * n
    for i, b in enumerate(problem.supply):
        k = m + i
        if b > 0:
            tail[k], head[k], flow[k] = i, root, b
        else:
            tail[k], head[k], flow[k] = root, i, -b
        cap[k], cost[k] = inf_cap, big
    parent = [root] * n + [-1]
    pred = [m + i for i in range(n)] + [-1]
    depth = [1] * n + [0]
    pot = [0] * (n + 1)

    def refresh() -> None:
        children: list[list[int]] = [[] for _ in range(n + 1)]
        for v in range(n):
            children[parent[v]].append(v)
        pot[root], depth[root] = 0, 0
        stack = [root]
        while stack:
            p = stack.pop()
            for v in children[p]:
                a = pred[v]
                pot[v] = pot[p] - cost[a] if tail[a] == v else pot[p] + cost[a]
                depth[v] = depth[p] + 1
                stack.append(v)

    cursor = 0

    def entering() -> int:
        nonlocal cursor
        if pivot_rule == "dantzig":
            best, best_v = -1, 0
            for e in range(m):
                if state[e] != TREE:
                    v = -state[e] * (cost[e] + pot[tail[e]] - pot[head[e]])
                    if v > best_v:
                        best, best_v = e, v
            return best
        for k in range(m):
            e = (cursor + k) % m
            if state[e] != TREE and -state[e] * (cost[e] + pot[tail[e]] - pot[head[e]]) > 0:
                cursor = (e + 1) % m
                return e
        return -1

    pivots = 0
    degenerate = 0
    refresh()
    while m > 0:
        e = entering()
        if e < 0:
            break
        if pivots >= max_iter:
            raise RuntimeError("network simplex exceeded max_iter")
        pivots += 1
        s, t = (tail[e], head[e]) if state[e] == LOWER else (head[e], tail[e])
        a, b = s, t
        while a != b:
            if depth[a] > depth[b]:
                a = parent[a]
            else:
                b = parent[b]
        apex = a
        delta = cap[e] - flow[e] if state[e] == LOWER else flow[e]
        leave, leave_node, t_side = e, -1, False
        x = s  # cycle runs apex -> ... -> s, so walk upward with strict <
        while x != apex:
            arc = pred[x]
            r = cap[arc] - flow[arc] if head[arc] == x else flow[arc]
            if r < delta:
                delta, leave, leave_node, t_side = r, arc, x, False
            x = parent[x]
        x = t  # t -> ... -> apex follows the cycle direction, "<=" keeps last
        while x != apex:
            arc = pred[x]
            r = cap[arc] - flow[arc] if tail[arc] == x else flow[arc]
            if r <= delta:
                delta, leave, leave_node, t_side = r, arc, x, True
            x = parent[x]
        if delta > 0:
            x = t
            while x != apex:
                arc = pred[x]
                flow[arc] += delta if tail[arc] == x else -delta
                x = parent[x]
            x = s
            while x != apex:
                arc = pred[x]
                flow[arc] += delta if head[arc] == x else -delta
                x = parent[x]
            flow[e] += delta if state[e] == LOWER else -delta
        else:
            degenerate += 1
        if leave == e:
            state[e] = -state[e]
            continue
        state[leave] = UPPER if flow[leave] == cap[leave] else LOWER
        y, z = (t, s) if t_side else (s, t)
        path = [y]
        while path[-1] != leave_node:
            path.append(parent[path[-1]])
        olds = [pred[v] for v in path]
        for i in range(len(path) - 1):
            parent[path[i + 1]] = path[i]
            pred[path[i + 1]] = olds[i]
        parent[y], pred[y] = z, e
        state[e] = TREE
        refresh()
    if any(flow[m + i] > 0 for i in range(n)):
        return FlowResult("network-simplex", False, iterations=pivots)
    out = flow[:m]
    return FlowResult("network-simplex", True, problem.cost_of(out), out, pivots,
                      {"degenerate": degenerate})

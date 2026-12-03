"""Residual graph and the shortest-path / cycle primitives shared by solvers."""
from __future__ import annotations

import heapq
from collections import deque
from fractions import Fraction

from .problem import MinCostFlowProblem

INF = float("inf")


class Residual:
    """Paired-edge residual graph; edge ``e`` and its reverse ``e ^ 1``."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.to: list[int] = []
        self.cap: list[int] = []
        self.cost: list[int] = []
        self.adj: list[list[int]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int, cost: int) -> int:
        """Add ``u -> v`` and its zero-capacity reverse; return forward id."""
        e = len(self.to)
        self.to += [v, u]
        self.cap += [cap, 0]
        self.cost += [cost, -cost]
        self.adj[u].append(e)
        self.adj[v].append(e + 1)
        return e

    def tail(self, e: int) -> int:
        return self.to[e ^ 1]

    def push(self, e: int, delta: int) -> None:
        self.cap[e] -= delta
        self.cap[e ^ 1] += delta

    def flow_on(self, e: int) -> int:
        """Flow currently routed on forward edge ``e``."""
        return self.cap[e ^ 1]


def build_residual(problem: MinCostFlowProblem) -> tuple[Residual, int, int]:
    """Residual graph with a super source ``n`` and super sink ``n + 1``.

    Problem arc ``i`` becomes edge ``2 * i``.  Supply nodes are connected from
    the super source, demand nodes to the super sink, both at zero cost.
    """
    problem.validate()
    n = problem.n
    res = Residual(n + 2)
    for i, a in enumerate(problem.arcs):
        res.add_edge(a.tail, a.head, problem.capacity(i), a.cost)
    s, t = n, n + 1
    for v, b in enumerate(problem.supply):
        if b > 0:
            res.add_edge(s, v, b, 0)
        elif b < 0:
            res.add_edge(v, t, -b, 0)
    return res, s, t


def bellman_ford(res: Residual, source: int) -> list[float]:
    """Single-source distances over residual edges (assumes no negative cycle
    reachable from ``source``; at most ``n`` passes are made)."""
    dist: list[float] = [INF] * res.n
    dist[source] = 0
    for _ in range(res.n):
        changed = False
        for u in range(res.n):
            if dist[u] == INF:
                continue
            for e in res.adj[u]:
                if res.cap[e] > 0 and dist[u] + res.cost[e] < dist[res.to[e]]:
                    dist[res.to[e]] = dist[u] + res.cost[e]
                    changed = True
        if not changed:
            break
    return dist


def find_negative_cycle(res: Residual) -> list[int] | None:
    """Return the edge ids of some negative-cost residual cycle, or ``None``."""
    n = res.n
    dist = [0] * n
    pred = [-1] * n
    x = -1
    for _ in range(n):
        x = -1
        for u in range(n):
            for e in res.adj[u]:
                if res.cap[e] > 0 and dist[u] + res.cost[e] < dist[res.to[e]]:
                    v = res.to[e]
                    dist[v] = dist[u] + res.cost[e]
                    pred[v] = e
                    x = v
        if x == -1:
            return None
    for _ in range(n):  # step back until certainly on the cycle
        x = res.tail(pred[x])
    cycle: list[int] = []
    v = x
    while True:
        e = pred[v]
        cycle.append(e)
        v = res.tail(e)
        if v == x:
            break
    cycle.reverse()
    return cycle


def min_mean_cycle(res: Residual) -> tuple[Fraction, list[int]] | None:
    """Karp's minimum cycle mean over residual edges, with cycle recovery."""
    n = res.n
    d: list[list[int | None]] = [[None] * n for _ in range(n + 1)]
    p = [[-1] * n for _ in range(n + 1)]
    d[0] = [0] * n
    for k in range(1, n + 1):
        prev, cur = d[k - 1], d[k]
        for u in range(n):
            du = prev[u]
            if du is None:
                continue
            for e in res.adj[u]:
                if res.cap[e] > 0:
                    v = res.to[e]
                    cand = du + res.cost[e]
                    if cur[v] is None or cand < cur[v]:
                        cur[v] = cand
                        p[k][v] = e
    best: tuple[Fraction, int] | None = None
    for v in range(n):
        if d[n][v] is None:
            continue
        worst = max(
            Fraction(d[n][v] - d[k][v], n - k)
            for k in range(n)
            if d[k][v] is not None
        )
        if best is None or worst < best[0]:
            best = (worst, v)
    if best is None:
        return None
    lam, v = best
    verts, edges = [v], []
    for k in range(n, 0, -1):
        e = p[k][v]
        edges.append(e)
        v = res.tail(e)
        verts.append(v)
    seen: dict[int, int] = {}
    for j, w in enumerate(verts):
        if w in seen:
            cyc = edges[seen[w]:j]
            cyc.reverse()
            return lam, cyc
        seen[w] = j
    return None  # unreachable: a walk of n edges repeats a vertex


def dijkstra(res: Residual, source: int, pot: list[float]) -> tuple[list[float], list[int]]:
    """Dijkstra on reduced costs ``c + pot[u] - pot[v]`` (must be >= 0)."""
    dist: list[float] = [INF] * res.n
    pred = [-1] * res.n
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        du, u = heapq.heappop(heap)
        if du > dist[u]:
            continue
        for e in res.adj[u]:
            if res.cap[e] > 0:
                v = res.to[e]
                nd = du + res.cost[e] + pot[u] - pot[v]
                if nd < dist[v]:
                    dist[v] = nd
                    pred[v] = e
                    heapq.heappush(heap, (nd, v))
    return dist, pred


def max_flow_bfs(res: Residual, s: int, t: int) -> int:
    """Edmonds-Karp max flow ignoring costs; returns the value pushed."""
    total = 0
    while True:
        pred = [-1] * res.n
        seen = [False] * res.n
        seen[s] = True
        q = deque([s])
        while q and not seen[t]:
            u = q.popleft()
            for e in res.adj[u]:
                v = res.to[e]
                if res.cap[e] > 0 and not seen[v]:
                    seen[v] = True
                    pred[v] = e
                    q.append(v)
        if not seen[t]:
            return total
        delta = min_on_path(res, pred, s, t)
        augment(res, pred, s, t, delta)
        total += delta


def min_on_path(res: Residual, pred: list[int], s: int, t: int) -> int:
    delta = None
    v = t
    while v != s:
        e = pred[v]
        delta = res.cap[e] if delta is None else min(delta, res.cap[e])
        v = res.tail(e)
    assert delta is not None
    return delta


def augment(res: Residual, pred: list[int], s: int, t: int, delta: int) -> None:
    v = t
    while v != s:
        e = pred[v]
        res.push(e, delta)
        v = res.tail(e)


def is_optimal(problem: MinCostFlowProblem, flow: list[int]) -> bool:
    """Independent optimality certificate: feasible and no negative residual
    cycle in the graph induced by ``flow``."""
    if not problem.check_flow(flow):
        return False
    res = Residual(problem.n)
    for i, a in enumerate(problem.arcs):
        e = res.add_edge(a.tail, a.head, problem.capacity(i), a.cost)
        res.push(e, flow[i])
    return find_negative_cycle(res) is None

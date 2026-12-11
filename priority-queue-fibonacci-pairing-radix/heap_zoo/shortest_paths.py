"""Graph generators and heap-parameterised shortest-path / MST algorithms."""
from __future__ import annotations

import heapq
import random
from dataclasses import dataclass, field
from typing import Callable

from .core import OpStats, PriorityQueue

Graph = list[list[tuple[int, int]]]  # adjacency list of (neighbour, weight)
HeapFactory = Callable[[], PriorityQueue]
INF = float("inf")


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------
def random_graph(n: int, m: int, max_w: int = 100, seed: int = 0, directed: bool = True) -> Graph:
    """Random multigraph-free sparse graph with a Hamiltonian backbone.

    A random path guarantees reachability from vertex ``order[0]``; the rest
    of the ``m`` edges are uniform.  Weights are integers in ``[1, max_w]``.
    """
    rng = random.Random(seed)
    g: Graph = [[] for _ in range(n)]
    order = list(range(n))
    rng.shuffle(order)
    seen: set[tuple[int, int]] = set()
    added = 0

    def add(u: int, v: int) -> None:
        nonlocal added
        w = rng.randint(1, max_w)
        g[u].append((v, w))
        seen.add((u, v))
        if not directed:
            g[v].append((u, w))
            seen.add((v, u))
        added += 1

    for a, b in zip(order, order[1:]):
        add(a, b)
    attempts = 0
    while added < m and attempts < 20 * m:
        attempts += 1
        u, v = rng.randrange(n), rng.randrange(n)
        if u != v and (u, v) not in seen:
            add(u, v)
    return g


def grid_graph(rows: int, cols: int, max_w: int = 20, seed: int = 0) -> Graph:
    """4-connected undirected grid with random integer weights."""
    rng = random.Random(seed)
    g: Graph = [[] for _ in range(rows * cols)]
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in ((0, 1), (1, 0)):
                rr, cc = r + dr, c + dc
                if rr < rows and cc < cols:
                    v, w = rr * cols + cc, rng.randint(1, max_w)
                    g[u].append((v, w))
                    g[v].append((u, w))
    return g


def decrease_key_stress_graph(n: int, seed: int = 0) -> Graph:
    """Dense DAG on which every pop improves every remaining vertex.

    Chain edges ``i -> i+1`` cost 1 while shortcut edges ``i -> j`` cost
    ``n + 2(n - i)`` (plus a tiny jitter), which shrinks with ``i``.  Going
    one step further along the chain is therefore always cheaper, giving
    Theta(n^2) decrease_key operations - the regime where Fibonacci and
    pairing heaps are designed to shine.
    """
    rng = random.Random(seed)
    g: Graph = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1:
                g[i].append((j, 1))
            else:
                g[i].append((j, n + 2 * (n - i) + (rng.randint(0, 1) if j > i + 2 else 0)))
    return g


# --------------------------------------------------------------------------
# Dijkstra
# --------------------------------------------------------------------------
@dataclass
class SSSPResult:
    dist: list[float]
    parent: list[int]
    stats: OpStats
    relaxations: int = 0
    extra: dict[str, int] = field(default_factory=dict)

    def path_to(self, t: int) -> list[int]:
        if self.dist[t] == INF:
            return []
        path = [t]
        while self.parent[path[-1]] != -1:
            path.append(self.parent[path[-1]])
        return path[::-1]


def dijkstra(graph: Graph, source: int, heap_factory: HeapFactory) -> SSSPResult:
    """Dijkstra using decrease_key: at most one heap entry per vertex."""
    n = len(graph)
    dist: list[float] = [INF] * n
    parent = [-1] * n
    handles: list[object | None] = [None] * n
    done = [False] * n
    heap = heap_factory()
    dist[source] = 0
    handles[source] = heap.push(0, source)
    relax = 0
    while heap:
        d, u = heap.pop()
        done[u] = True
        for v, w in graph[u]:
            if w < 0:
                raise ValueError("negative edge weight")
            nd = d + w
            if nd < dist[v] and not done[v]:
                relax += 1
                if handles[v] is None:
                    handles[v] = heap.push(nd, v)
                else:
                    heap.decrease_key(handles[v], nd)
                dist[v] = nd
                parent[v] = u
    return SSSPResult(dist, parent, heap.stats, relax)


def dijkstra_lazy(graph: Graph, source: int, heap_factory: HeapFactory) -> SSSPResult:
    """Dijkstra with lazy deletion: duplicates are pushed, stale ones skipped.

    Works with any heap, including the monotone radix heap.
    """
    n = len(graph)
    dist: list[float] = [INF] * n
    parent = [-1] * n
    heap = heap_factory()
    dist[source] = 0
    heap.push(0, source)
    relax = stale = 0
    while heap:
        d, u = heap.pop()
        if d > dist[u]:
            stale += 1
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                relax += 1
                heap.push(nd, v)
    return SSSPResult(dist, parent, heap.stats, relax, {"stale_pops": stale})


def dijkstra_heapq(graph: Graph, source: int) -> list[float]:
    """Reference implementation on top of :mod:`heapq` (distances only)."""
    dist: list[float] = [INF] * len(graph)
    dist[source] = 0
    pq = [(0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in graph[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(pq, (d + w, v))
    return dist


def bellman_ford(graph: Graph, source: int) -> list[float]:
    """Slow O(VE) oracle used to validate Dijkstra variants."""
    n = len(graph)
    dist: list[float] = [INF] * n
    dist[source] = 0
    for _ in range(n - 1):
        changed = False
        for u in range(n):
            if dist[u] == INF:
                continue
            for v, w in graph[u]:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    changed = True
        if not changed:
            break
    return dist


# --------------------------------------------------------------------------
# Other heap clients
# --------------------------------------------------------------------------
def prim_mst(graph: Graph, heap_factory: HeapFactory, root: int = 0) -> tuple[int, list[tuple[int, int]]]:
    """Prim's algorithm with decrease_key on an undirected graph.

    Returns ``(total_weight, edges)`` for the component containing ``root``.
    """
    n = len(graph)
    key: list[float] = [INF] * n
    link = [-1] * n
    handles: list[object | None] = [None] * n
    in_tree = [False] * n
    heap = heap_factory()
    key[root] = 0
    handles[root] = heap.push(0, root)
    total, edges = 0, []
    while heap:
        k, u = heap.pop()
        in_tree[u] = True
        if link[u] != -1:
            total += int(k)
            edges.append((link[u], u))
        for v, w in graph[u]:
            if not in_tree[v] and w < key[v]:
                key[v] = w
                link[v] = u
                if handles[v] is None:
                    handles[v] = heap.push(w, v)
                else:
                    heap.decrease_key(handles[v], w)
    return total, edges


def heap_sort(items: list, heap_factory: HeapFactory) -> list:
    """Sort by pushing everything and draining the heap."""
    heap = heap_factory()
    for x in items:
        heap.push(x, None)
    return [k for k, _ in heap.drain()]


def merge_sorted_runs(runs: list[list], heap_factory: HeapFactory) -> list:
    """k-way merge of sorted lists using a heap of run heads."""
    heap = heap_factory()
    for r, run in enumerate(runs):
        if run:
            heap.push(run[0], (r, 0))
    out = []
    while heap:
        k, (r, i) = heap.pop()
        out.append(k)
        if i + 1 < len(runs[r]):
            heap.push(runs[r][i + 1], (r, i + 1))
    return out

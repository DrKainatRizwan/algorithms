"""Iterative compression for Odd Cycle Transversal and Feedback Vertex Set.

Both problems are hereditary, so vertices can be inserted one at a time.  When
the maintained solution grows to ``k + 1`` a *compression step* either shrinks
it back to ``k`` or proves that no solution of size ``k`` exists.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import Callable

from .graph import Graph

Compressor = Callable[[Graph, set[int], int], "set[int] | None"]


def _iterative_compression(g: Graph, k: int, compress: Compressor) -> set[int] | None:
    if k < 0:
        return None
    solution: set[int] = set()
    seen: list[int] = []
    for v in g.vertices:
        seen.append(v)
        solution.add(v)
        if len(solution) > k:
            smaller = compress(g.subgraph(seen), solution, k)
            if smaller is None:
                return None
            solution = smaller
    return solution


# -- Odd Cycle Transversal (Reed, Smith and Vetta) ---------------------------

def min_vertex_separator(g: Graph, sources: set[int], sinks: set[int],
                         limit: int) -> set[int] | None:
    """Smallest vertex set (size <= limit) meeting every sources-sinks path.

    Terminals may be deleted.  Each vertex is split into an in/out pair joined
    by a unit-capacity arc, and BFS augmenting paths give a maximum flow.
    """
    source, sink = ("s", 0), ("t", 0)
    capacity: dict[tuple, dict[tuple, int]] = {}
    big = len(g) + 1

    def arc(a: tuple, b: tuple, c: int) -> None:
        capacity.setdefault(a, {})[b] = c
        capacity.setdefault(b, {}).setdefault(a, 0)

    for v in g.adj:
        arc(("in", v), ("out", v), 1)
        for u in g.adj[v]:
            arc(("out", v), ("in", u), big)
    for v in sources:
        arc(source, ("in", v), big)
    for v in sinks:
        arc(("out", v), sink, big)
    flow = 0
    while True:
        parent: dict[tuple, tuple] = {source: source}
        queue = [source]
        for node in queue:
            for nxt, residual in capacity.get(node, {}).items():
                if residual > 0 and nxt not in parent:
                    parent[nxt] = node
                    queue.append(nxt)
        if sink not in parent:
            return {v for v in g.adj if ("in", v) in parent and ("out", v) not in parent}
        flow += 1
        if flow > limit:
            return None
        node = sink
        while node != source:
            prev = parent[node]
            capacity[prev][node] -= 1
            capacity[node][prev] += 1
            node = prev


def _compress_oct(g: Graph, old: set[int], k: int) -> set[int] | None:
    """Try all 3^|old| fates of the old solution: delete, left or right."""
    rest = g.without(old)
    colour = rest.two_colouring()
    assert colour is not None, "old solution must be a transversal"
    members = sorted(old)
    for fate in product((None, 0, 1), repeat=len(members)):
        budget = k - fate.count(None)
        if budget < 0:
            continue
        side = {v: f for v, f in zip(members, fate) if f is not None}
        if any(side.get(u) == side[v] for v in side for u in g.adj[v]):
            continue
        keep_parity: set[int] = set()
        flip_parity: set[int] = set()
        for v, s in side.items():
            for u in g.adj[v]:
                if u in colour:
                    # u must take side 1 - s, relative to its current colour.
                    (flip_parity if colour[u] ^ (1 - s) else keep_parity).add(u)
        cut = min_vertex_separator(rest, keep_parity, flip_parity, budget)
        if cut is not None:
            return cut | {v for v, f in zip(members, fate) if f is None}
    return None


def odd_cycle_transversal(g: Graph, k: int) -> set[int] | None:
    """At most ``k`` vertices whose removal makes ``g`` bipartite, or ``None``."""
    return _iterative_compression(g, k, _compress_oct)


# -- Feedback Vertex Set (Chen, Fomin, Liu, Lu and Villanger) ----------------

def _components(g: Graph, within: set[int]) -> dict[int, int]:
    label: dict[int, int] = {}
    for root in within:
        if root in label:
            continue
        label[root] = root
        stack = [root]
        while stack:
            u = stack.pop()
            for v in g.adj[u] & within:
                if v not in label:
                    label[v] = root
                    stack.append(v)
    return label


def _disjoint_fvs(g: Graph, fixed: set[int], k: int) -> set[int] | None:
    """FVS of size <= k avoiding ``fixed``, where G[fixed] and G - fixed are forests."""
    if k < 0:
        return None
    free = set(g.adj) - fixed
    if not free:
        return set()
    label = _components(g, fixed)
    branch = None
    for v in sorted(free):
        anchors = g.adj[v] & fixed
        if len({label[u] for u in anchors}) < len(anchors):
            # v closes a cycle with one fixed tree, so it must be deleted.
            rest = _disjoint_fvs(g.without({v}), fixed, k - 1)
            return None if rest is None else rest | {v}
        if branch is None and len(anchors) >= 2:
            branch = v
    if branch is not None:
        rest = _disjoint_fvs(g.without({branch}), fixed, k - 1)
        if rest is not None:
            return rest | {branch}
        return _disjoint_fvs(g, fixed | {branch}, k)
    # A leaf of the free forest now has degree at most two: deleting it is
    # never better than deleting its free neighbour, so it needs no branching.
    leaf = next(v for v in sorted(free) if len(g.adj[v] & free) <= 1)
    if len(g.adj[leaf]) <= 1:
        return _disjoint_fvs(g.without({leaf}), fixed, k)
    return _disjoint_fvs(g, fixed | {leaf}, k)


def _compress_fvs(g: Graph, old: set[int], k: int) -> set[int] | None:
    members = sorted(old)
    for size in range(min(k, len(members)) + 1):
        for deleted in combinations(members, size):
            stay = old - set(deleted)
            if not g.subgraph(stay).is_forest():
                continue
            rest = _disjoint_fvs(g.without(deleted), stay, k - size)
            if rest is not None:
                return rest | set(deleted)
    return None


def feedback_vertex_set(g: Graph, k: int) -> set[int] | None:
    """At most ``k`` vertices whose removal makes ``g`` acyclic, or ``None``."""
    return _iterative_compression(g, k, _compress_fvs)

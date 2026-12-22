"""Frontier-based ZDD construction of all simple paths (Knuth's *Simpath*).

Edges are decided one at a time.  The only information that matters about the
past is, for each vertex on the frontier, its *mate*: itself if untouched,
``None`` if it already has degree two, or the far end of the path fragment it
terminates.  Equal mate states share a sub-diagram.
"""

from __future__ import annotations

from typing import Hashable, Sequence

from .zdd import BASE, EMPTY, ZDD

Edge = tuple[Hashable, Hashable]


def grid_graph(side: int) -> list[Edge]:
    """Edges of a ``side x side`` grid of points, ordered to keep frontiers small."""
    edges: list[Edge] = []
    for d in range(2 * side - 1):
        for r in range(max(0, d - side + 1), min(side, d + 1)):
            c = d - r
            if c + 1 < side:
                edges.append(((r, c), (r, c + 1)))
            if r + 1 < side:
                edges.append(((r, c), (r + 1, c)))
    return edges


def simple_paths(edges: Sequence[Edge], source: Hashable, target: Hashable) -> tuple[ZDD, int]:
    """Return a ZDD over edge indices holding every simple source-target path.

    A virtual edge joins ``target`` back to ``source``, turning the task into
    finding the single cycle that uses it.
    """
    if source == target:
        raise ValueError("source and target must differ")
    m = len(edges)
    zdd = ZDD(m)
    first: dict[Hashable, int] = {}
    last: dict[Hashable, int] = {}
    for i, edge in enumerate(edges):
        for v in edge:
            first.setdefault(v, i)
            last[v] = i
    if source not in first or target not in first:
        return zdd, EMPTY
    first[source] = first[target] = 0
    active: list[list[Hashable]] = [
        [v for v in first if first[v] <= i <= last[v]] for i in range(m)
    ]
    memo: dict[tuple[int, tuple], int] = {}

    def advance(i: int, mate: dict) -> int:
        """Retire vertices whose last edge is ``i`` and recurse."""
        for v in edges[i]:
            # A fragment may not end at a vertex that can never be revisited.
            if last[v] == i and mate.get(v, v) not in (v, None):
                return EMPTY
        if i + 1 == m:
            return EMPTY
        return build(i + 1, tuple(mate.get(v, v) for v in active[i + 1]))

    def build(i: int, state: tuple) -> int:
        key = (i, state)
        if key in memo:
            return memo[key]
        mate = dict(zip(active[i], state))
        u, v = edges[i]
        a, b = mate.get(u, u), mate.get(v, v)
        low = advance(i, dict(mate))
        high = EMPTY
        if a is not None and b is not None and u != v:
            if a == v:
                # Closing a cycle: valid only if no other fragment is left open.
                if all(x in (u, v) or m_ in (x, None) for x, m_ in mate.items()):
                    high = BASE
            else:
                if a != u:
                    mate[u] = None
                if b != v:
                    mate[v] = None
                mate[a] = b
                mate[b] = a
                high = advance(i, mate)
        memo[key] = zdd.mk(i, low, high)
        return memo[key]

    start = {source: target, target: source}
    return zdd, build(0, tuple(start.get(v, v) for v in active[0]))

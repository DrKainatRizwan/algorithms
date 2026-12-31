"""Kernelisation and bounded search trees for Vertex Cover.

A *kernelisation* maps an instance ``(G, k)`` in polynomial time to an
equivalent instance whose size depends only on ``k``.  Three classical
reductions are provided: Buss' high-degree rule, crown decompositions and the
Nemhauser-Trotter linear-programming theorem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .graph import Graph


@dataclass
class Kernel:
    """Reduced instance.

    ``forced`` vertices belong to some optimal cover; a cover of ``graph`` of
    size at most ``k`` united with ``forced`` solves the original instance.
    """

    graph: Graph
    k: int
    forced: set[int] = field(default_factory=set)
    feasible: bool = True


@dataclass
class SearchStats:
    nodes: int = 0


def bipartite_matching(adj: dict[int, set[int]]) -> dict[int, int]:
    """Maximum matching (left -> right) by Kuhn's augmenting paths, O(VE)."""
    match_right: dict[int, int] = {}
    for source in sorted(adj):
        # Iterative DFS so that long augmenting paths cannot overflow.
        came_from: dict[int, int] = {}
        stack = [source]
        end = None
        while stack and end is None:
            u = stack.pop()
            for v in adj[u]:
                if v in came_from:
                    continue
                came_from[v] = u
                if v not in match_right:
                    end = v
                    break
                stack.append(match_right[v])
        if end is None:
            continue
        previous = {left: right for right, left in match_right.items()}
        v = end
        while True:
            u = came_from[v]
            match_right[v] = u
            if u == source:
                break
            v = previous[u]
    return {u: v for v, u in match_right.items()}


def konig_cover(adj: dict[int, set[int]], matching: dict[int, int]) -> tuple[set[int], set[int]]:
    """Minimum vertex cover of a bipartite graph from a maximum matching.

    Returns ``(left_part, right_part)`` following Konig's construction: with Z
    the vertices reachable by alternating paths from unmatched left vertices,
    the cover is (L minus Z) together with (R intersect Z).
    """
    match_right = {v: u for u, v in matching.items()}
    seen_left = {u for u in adj if u not in matching}
    seen_right: set[int] = set()
    stack = list(seen_left)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in seen_right:
                continue
            seen_right.add(v)
            w = match_right.get(v)
            if w is not None and w not in seen_left:
                seen_left.add(w)
                stack.append(w)
    return set(adj) - seen_left, seen_right


def lp_reduction(g: Graph) -> tuple[set[int], set[int], set[int]]:
    """Half-integral optimum of the Vertex Cover LP.

    Returns the vertex sets with LP value ``(1, 0, 1/2)``.  The LP is solved
    combinatorially on the bipartite double cover.  By Nemhauser-Trotter some
    optimal cover contains all of the 1-set and none of the 0-set, and the
    half set has at most twice as many vertices as the optimal cover of G.
    """
    double = {v: set(g.adj[v]) for v in g.adj}
    left, right = konig_cover(double, bipartite_matching(double))
    ones = left & right
    halves = left ^ right
    return ones, set(g.adj) - ones - halves, halves


def crown_reduction(g: Graph) -> tuple[Graph, set[int]]:
    """Repeatedly remove crowns ``(C, H)``; returns the rest and the heads taken.

    A crown is an independent set C with neighbourhood H such that H can be
    matched into C.  Some optimal cover then contains H and avoids C.
    """
    work = g.copy()
    taken: set[int] = set()
    while True:
        for v in [v for v, ns in work.adj.items() if not ns]:
            work.remove_vertex(v)
        saturated: set[int] = set()
        for u, v in work.edges():
            if u not in saturated and v not in saturated:
                saturated.update((u, v))
        outside = {v: set(work.adj[v]) for v in work.adj if v not in saturated}
        matching = bipartite_matching(outside)
        cover_left, head = konig_cover(outside, matching)
        if not head:
            return work, taken
        crown = {u for u, v in matching.items() if v in head and u not in cover_left}
        taken |= head
        for v in head | crown:
            work.remove_vertex(v)


def kernelise(g: Graph, k: int) -> Kernel:
    """Combine the high-degree, isolated-vertex and LP rules until stable.

    The resulting kernel has at most ``2k`` vertices.
    """
    work = g.copy()
    forced: set[int] = set()
    while k >= 0:
        high = next((v for v, ns in work.adj.items() if len(ns) > k), None)
        if high is not None:
            work.remove_vertex(high)
            forced.add(high)
            k -= 1
            continue
        for v in [v for v, ns in work.adj.items() if not ns]:
            work.remove_vertex(v)
        ones, zeros, halves = lp_reduction(work)
        if len(ones) + len(halves) / 2 > k:
            break
        if not ones and not zeros:
            return Kernel(work, k, forced)
        forced |= ones
        k -= len(ones)
        work = work.subgraph(halves)
    return Kernel(Graph(), k, forced, feasible=False)


def _branch(g: Graph, k: int, stats: SearchStats) -> set[int] | None:
    """Search tree for a vertex cover of size <= k; mutates ``g``."""
    stats.nodes += 1
    cover: set[int] = set()

    def take(v: int) -> None:
        nonlocal k
        cover.add(v)
        g.remove_vertex(v)
        k -= 1

    changed = True
    while changed and k >= 0:
        changed = False
        for v in list(g.adj):
            if v not in g.adj:
                continue
            degree = len(g.adj[v])
            if degree == 0:
                g.remove_vertex(v)
            elif degree == 1:
                take(next(iter(g.adj[v])))
                changed = True
            elif degree > k:
                take(v)
                changed = True
            if k < 0:
                return None
    if k < 0:
        return None
    if not g.adj:
        return cover
    pivot = max(g.adj, key=lambda v: (len(g.adj[v]), -v))
    degree = len(g.adj[pivot])
    if g.num_edges() > k * degree:
        return None
    if degree == 2:
        # Only disjoint cycles remain: take any vertex, the rest unravels.
        take(pivot)
        rest = _branch(g, k, stats)
        return None if rest is None else cover | rest
    for chosen in ({pivot}, set(g.adj[pivot])):
        if len(chosen) <= k:
            rest = _branch(g.without(chosen), k - len(chosen), stats)
            if rest is not None:
                return cover | chosen | rest
    return None


def vertex_cover(g: Graph, k: int, *, use_kernel: bool = True,
                 stats: SearchStats | None = None) -> set[int] | None:
    """Return a vertex cover with at most ``k`` vertices, or ``None``."""
    stats = stats if stats is not None else SearchStats()
    if k < 0:
        return None
    if not use_kernel:
        return _branch(g.copy(), k, stats)
    kernel = kernelise(g, k)
    if not kernel.feasible:
        return None
    rest = _branch(kernel.graph, kernel.k, stats)
    return None if rest is None else kernel.forced | rest


def minimum_vertex_cover(g: Graph, stats: SearchStats | None = None) -> set[int]:
    """Optimal cover by increasing ``k`` from the LP lower bound."""
    ones, _, halves = lp_reduction(g)
    k = len(ones) + (len(halves) + 1) // 2
    while True:
        solution = vertex_cover(g, k, stats=stats)
        if solution is not None:
            return solution
        k += 1

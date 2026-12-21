"""Weisfeiler-Leman colour refinement (1-WL and folklore 2-WL).

Colours are always *ranks* of signatures, so they are invariant under vertex
renaming and can be compared between graphs refined with a shared palette.
"""
from __future__ import annotations

from collections import Counter

from .graph import Graph


def _rank(signatures: list) -> list[int]:
    order = {s: i for i, s in enumerate(sorted(set(signatures)))}
    return [order[s] for s in signatures]


def refine_step(g: Graph, colors: list[int]) -> list[int]:
    sigs = [(colors[v], tuple(sorted(colors[u] for u in g.adj[v]))) for v in range(g.n)]
    return _rank(sigs)


def color_refinement(g: Graph, initial: list[int] | None = None) -> list[int]:
    """Coarsest equitable partition (1-WL stable colouring) as canonical colour ranks."""
    colors = _rank(list(initial)) if initial is not None else [0] * g.n
    if g.n == 0:
        return []
    k = len(set(colors))
    while True:
        new = refine_step(g, colors)
        k_new = len(set(new))
        colors = new
        if k_new == k:
            return colors
        k = k_new


def _union(a: Graph, b: Graph) -> Graph:
    return Graph(a.n + b.n, a.edges() + [(u + a.n, v + a.n) for u, v in b.edges()])


def wl1_equivalent(a: Graph, b: Graph) -> bool:
    """True if 1-WL cannot tell ``a`` and ``b`` apart (necessary for isomorphism)."""
    if a.n != b.n or a.m != b.m:
        return False
    col = color_refinement(_union(a, b))
    return Counter(col[: a.n]) == Counter(col[a.n:])


def _pair_init(g: Graph, u: int, v: int) -> tuple:
    return (0 if u == v else (1 if g.has_edge(u, v) else 2),)


def wl2_colors(graphs: list[Graph], max_rounds: int | None = None) -> list[list[list[int]]]:
    """Folklore 2-WL on vertex pairs, refined with a palette shared across ``graphs``.

    Update rule: ``c'(u,v) = (c(u,v), {{ (c(u,w), c(w,v)) : w }})``.
    Returns, per graph, an ``n x n`` matrix of colour ranks.
    """
    cols = []
    flat = []
    for g in graphs:
        c = [[_pair_init(g, u, v) for v in range(g.n)] for u in range(g.n)]
        cols.append(c)
        flat.extend(x for row in c for x in row)
    palette = {s: i for i, s in enumerate(sorted(set(flat)))}
    cols = [[[palette[x] for x in row] for row in c] for c in cols]
    k = len(palette)
    rounds = 0
    while max_rounds is None or rounds < max_rounds:
        sigs = []
        for g, c in zip(graphs, cols):
            n = g.n
            sigs.append([[(c[u][v], tuple(sorted((c[u][w], c[w][v]) for w in range(n))))
                          for v in range(n)] for u in range(n)])
        palette = {s: i for i, s in enumerate(sorted({x for s in sigs for row in s for x in row}))}
        cols = [[[palette[x] for x in row] for row in s] for s in sigs]
        rounds += 1
        if len(palette) == k:
            break
        k = len(palette)
    return cols


def wl2_equivalent(a: Graph, b: Graph) -> bool:
    """True if folklore 2-WL cannot distinguish the graphs."""
    if a.n != b.n or a.m != b.m:
        return False
    ca, cb = wl2_colors([a, b])
    return Counter(x for r in ca for x in r) == Counter(x for r in cb for x in r)

"""Canonical labelling by individualisation-refinement with automorphism pruning.

The search tree branches on a vertex of the first smallest non-trivial cell of
the equitable partition. Leaves (discrete partitions) give a relabelled edge
list; the lexicographically smallest one is the canonical form. Automorphisms
discovered by matching leaves prune orbit-equivalent branches, and the product
of orbit sizes along the leftmost path yields ``|Aut(G)|`` (orbit-stabiliser).
"""
from __future__ import annotations

from dataclasses import dataclass

from .graph import Graph
from .refinement import refine_step


@dataclass
class CanonicalResult:
    graph: Graph               # canonical representative
    labeling: list[int]        # original vertex -> canonical vertex
    aut_size: int              # |Aut(G)|
    generators: list[list[int]]  # automorphisms found (vertex -> vertex)
    leaves: int                # search-tree leaves visited


def _equitable(g: Graph, colors: list[int]) -> list[int]:
    k = len(set(colors))
    while True:
        new = refine_step(g, colors)
        k2 = len(set(new))
        colors = new
        if k2 == k:
            return colors
        k = k2


def _individualize(colors: list[int], v: int) -> list[int]:
    return [2 * c + (0 if i == v else 1) for i, c in enumerate(colors)]


def _certificate(g: Graph, labeling: list[int]) -> tuple:
    return tuple(sorted((min(labeling[u], labeling[v]), max(labeling[u], labeling[v]))
                        for u, v in g.edges()))


class _Orbits:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def canonical_form(g: Graph) -> CanonicalResult:
    n = g.n
    if n == 0:
        return CanonicalResult(g, [], 1, [], 1)
    gens: list[list[int]] = []
    state: dict = {"first": None, "best": None, "leaves": 0, "matched": False}

    def orbits_fixing(prefix: list[int]) -> _Orbits:
        orb = _Orbits(n)
        for a in gens:
            if all(a[x] == x for x in prefix):
                for v in range(n):
                    orb.union(v, a[v])
        return orb

    def target_cell(colors: list[int]) -> list[int]:
        cells: dict[int, list[int]] = {}
        for v, c in enumerate(colors):
            cells.setdefault(c, []).append(v)
        multi = [(c, vs) for c, vs in cells.items() if len(vs) > 1]
        return min(multi, key=lambda t: (len(t[1]), t[0]))[1]

    def search(colors: list[int], prefix: list[int], stop: bool) -> None:
        """Explore a subtree. With ``stop`` the walk ends at the first leaf matching the
        first leaf's certificate (the whole subtree is then an image of an explored one)."""
        colors = _equitable(g, colors)
        if len(set(colors)) == n:
            state["leaves"] += 1
            cert = _certificate(g, colors)
            if cert < state["best"][0]:
                state["best"] = (cert, colors)
            if cert == state["first"][0]:
                inv = {c: v for v, c in enumerate(state["first"][1])}
                gens.append([inv[colors[v]] for v in range(n)])
                state["matched"] = True
            return
        cell = target_cell(colors)
        explored: list[int] = []
        for v in cell:
            orb = orbits_fixing(prefix)
            if any(orb.find(v) == orb.find(w) for w in explored):
                continue
            search(_individualize(colors, v), prefix + [v], stop)
            explored.append(v)
            if stop and state["matched"]:
                return

    # Automorphism "match" aborts a subtree only when the subtree root is a non-first
    # child of a first-path node; we implement this by a dedicated first-path driver.
    def first_path(colors: list[int], prefix: list[int]) -> int:
        colors = _equitable(g, colors)
        if len(set(colors)) == n:
            state["leaves"] += 1
            cert = _certificate(g, colors)
            state["first"] = (cert, colors)
            state["best"] = (cert, colors)
            return 1
        cell = target_cell(colors)
        v0 = cell[0]
        size = first_path(_individualize(colors, v0), prefix + [v0])
        explored = [v0]
        for v in cell[1:]:
            orb = orbits_fixing(prefix)
            if any(orb.find(v) == orb.find(w) for w in explored):
                continue
            state["matched"] = False
            search(_individualize(colors, v), prefix + [v], True)
            explored.append(v)
        orb = orbits_fixing(prefix)
        return size * sum(1 for w in cell if orb.find(w) == orb.find(v0))

    aut = first_path([0] * n, [])
    cert, lab = state["best"]
    canon = Graph(n, list(cert))
    return CanonicalResult(canon, list(lab), aut, gens, state["leaves"])


def are_isomorphic(a: Graph, b: Graph) -> bool:
    """Isomorphism test via canonical forms."""
    if a.n != b.n or a.m != b.m or a.degree_sequence() != b.degree_sequence():
        return False
    return canonical_form(a).graph == canonical_form(b).graph


def automorphism_group_size(g: Graph) -> int:
    return canonical_form(g).aut_size

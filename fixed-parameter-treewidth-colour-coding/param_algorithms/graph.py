"""A small simple-undirected-graph type, instance generators and checkers."""

from __future__ import annotations

from typing import Iterable, Iterator

import numpy as np

Edge = tuple[int, int]


class Graph:
    """Simple undirected graph on integer vertices, stored as adjacency sets."""

    def __init__(self, vertices: Iterable[int] = (), edges: Iterable[Edge] = ()) -> None:
        self.adj: dict[int, set[int]] = {v: set() for v in vertices}
        for u, v in edges:
            self.add_edge(u, v)

    def add_vertex(self, v: int) -> None:
        self.adj.setdefault(v, set())

    def add_edge(self, u: int, v: int) -> None:
        """Insert the edge uv; self-loops are rejected."""
        if u == v:
            raise ValueError("self-loops are not supported")
        self.adj.setdefault(u, set()).add(v)
        self.adj.setdefault(v, set()).add(u)

    def remove_vertex(self, v: int) -> None:
        for u in self.adj.pop(v):
            self.adj[u].discard(v)

    def copy(self) -> "Graph":
        clone = Graph()
        clone.adj = {v: set(ns) for v, ns in self.adj.items()}
        return clone

    def subgraph(self, keep: Iterable[int]) -> "Graph":
        """Subgraph induced by ``keep``."""
        kept = set(keep)
        sub = Graph()
        sub.adj = {v: self.adj[v] & kept for v in self.adj if v in kept}
        return sub

    def without(self, removed: Iterable[int]) -> "Graph":
        gone = set(removed)
        return self.subgraph(v for v in self.adj if v not in gone)

    @property
    def vertices(self) -> list[int]:
        return sorted(self.adj)

    def edges(self) -> Iterator[Edge]:
        for u in sorted(self.adj):
            for v in sorted(self.adj[u]):
                if u < v:
                    yield u, v

    def num_edges(self) -> int:
        return sum(len(ns) for ns in self.adj.values()) // 2

    def __len__(self) -> int:
        return len(self.adj)

    # -- certificates ------------------------------------------------------

    def is_vertex_cover(self, cover: Iterable[int]) -> bool:
        return self.without(cover).num_edges() == 0

    def is_forest(self) -> bool:
        """True when the graph is acyclic (union-find over the edges)."""
        parent = {v: v for v in self.adj}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for u, v in self.edges():
            a, b = find(u), find(v)
            if a == b:
                return False
            parent[a] = b
        return True

    def two_colouring(self) -> dict[int, int] | None:
        """Return a proper 2-colouring, or ``None`` if the graph has an odd cycle."""
        colour: dict[int, int] = {}
        for root in self.vertices:
            if root in colour:
                continue
            colour[root] = 0
            stack = [root]
            while stack:
                u = stack.pop()
                for v in self.adj[u]:
                    if v not in colour:
                        colour[v] = 1 - colour[u]
                        stack.append(v)
                    elif colour[v] == colour[u]:
                        return None
        return colour


# -- generators ------------------------------------------------------------

def gnp(n: int, p: float, rng: np.random.Generator) -> Graph:
    """Erdos-Renyi random graph G(n, p)."""
    g = Graph(range(n))
    upper = np.triu(rng.random((n, n)) < p, 1)
    for u, v in zip(*np.nonzero(upper)):
        g.add_edge(int(u), int(v))
    return g


def planted_cover(n: int, k: int, m: int, rng: np.random.Generator) -> Graph:
    """Graph on ``n`` vertices whose ``m`` edges all touch vertices ``0..k-1``."""
    if not 0 < k < n:
        raise ValueError("need 0 < k < n")
    if m > k * (k - 1) // 2 + k * (n - k):
        raise ValueError("too many edges for the planted cover")
    g = Graph(range(n))
    while g.num_edges() < m:
        u = int(rng.integers(k))
        v = int(rng.integers(n))
        if u != v:
            g.add_edge(u, v)
    return g


def partial_k_tree(n: int, k: int, keep: float, rng: np.random.Generator) -> Graph:
    """Random partial k-tree: treewidth is at most ``k`` by construction."""
    if n <= k:
        raise ValueError("need n > k")
    cliques: list[tuple[int, ...]] = [tuple(range(k))]
    edges: list[Edge] = [(i, j) for i in range(k) for j in range(i + 1, k)]
    for v in range(k, n):
        base = cliques[int(rng.integers(len(cliques)))]
        edges.extend((u, v) for u in base)
        cliques.extend(base[:i] + base[i + 1:] + (v,) for i in range(k))
    g = Graph(range(n))
    for u, v in edges:
        if rng.random() < keep:
            g.add_edge(u, v)
    return g


def grid(rows: int, cols: int) -> Graph:
    """The ``rows x cols`` grid graph (treewidth ``min(rows, cols)``)."""
    g = Graph(range(rows * cols))
    for r in range(rows):
        for c in range(cols):
            v = r * cols + c
            if c + 1 < cols:
                g.add_edge(v, v + 1)
            if r + 1 < rows:
                g.add_edge(v, v + cols)
    return g

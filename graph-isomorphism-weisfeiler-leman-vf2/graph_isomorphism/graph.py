"""Simple undirected graph container."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


class Graph:
    """Simple undirected graph on vertices ``0..n-1`` (no loops, no multi-edges)."""

    def __init__(self, n: int, edges: Iterable[tuple[int, int]] = ()) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.n = n
        adj: list[set[int]] = [set() for _ in range(n)]
        for u, v in edges:
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"edge ({u}, {v}) out of range")
            if u == v:
                raise ValueError("self-loops are not supported")
            adj[u].add(v)
            adj[v].add(u)
        self.adj: list[frozenset[int]] = [frozenset(a) for a in adj]

    # ------------------------------------------------------------------ basics
    @property
    def m(self) -> int:
        return sum(len(a) for a in self.adj) // 2

    def degree(self, v: int) -> int:
        return len(self.adj[v])

    def degree_sequence(self) -> list[int]:
        return sorted(len(a) for a in self.adj)

    def has_edge(self, u: int, v: int) -> bool:
        return v in self.adj[u]

    def edges(self) -> list[tuple[int, int]]:
        return [(u, v) for u in range(self.n) for v in sorted(self.adj[u]) if u < v]

    def adjacency_matrix(self) -> np.ndarray:
        a = np.zeros((self.n, self.n), dtype=np.int8)
        for u, v in self.edges():
            a[u, v] = a[v, u] = 1
        return a

    # ------------------------------------------------------------- transforms
    def relabel(self, perm: Sequence[int]) -> "Graph":
        """Return the graph where vertex ``v`` is renamed ``perm[v]``."""
        if sorted(perm) != list(range(self.n)):
            raise ValueError("perm must be a permutation of range(n)")
        return Graph(self.n, [(perm[u], perm[v]) for u, v in self.edges()])

    def is_isomorphism(self, other: "Graph", mapping: Sequence[int]) -> bool:
        """Check that ``mapping`` (self vertex -> other vertex) is an isomorphism."""
        if self.n != other.n or self.m != other.m or sorted(mapping) != list(range(self.n)):
            return False
        return all(other.has_edge(mapping[u], mapping[v]) for u, v in self.edges())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Graph) and self.n == other.n and self.adj == other.adj

    def __hash__(self) -> int:
        return hash((self.n, tuple(self.edges())))

    def __repr__(self) -> str:
        return f"Graph(n={self.n}, m={self.m})"

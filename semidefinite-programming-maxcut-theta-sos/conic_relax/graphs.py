"""Small weighted undirected graphs and the families used in the experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Graph:
    """Undirected graph stored as a symmetric weight matrix with zero diagonal."""

    weights: np.ndarray

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if w.ndim != 2 or w.shape[0] != w.shape[1]:
            raise ValueError("weight matrix must be square")
        if not np.allclose(w, w.T):
            raise ValueError("weight matrix must be symmetric")
        if np.any(np.diag(w) != 0):
            raise ValueError("self-loops are not allowed")
        object.__setattr__(self, "weights", w)

    @property
    def n(self) -> int:
        """Number of vertices."""
        return self.weights.shape[0]

    def edges(self) -> list[tuple[int, int]]:
        """Edges ``(i, j)`` with ``i < j`` and non-zero weight."""
        rows, cols = np.nonzero(np.triu(self.weights, 1))
        return [(int(i), int(j)) for i, j in zip(rows, cols)]

    def laplacian(self) -> np.ndarray:
        """Weighted graph Laplacian ``D - W``."""
        return np.diag(self.weights.sum(axis=1)) - self.weights

    def complement(self) -> "Graph":
        """Unweighted complement graph."""
        adj = (self.weights == 0).astype(float)
        np.fill_diagonal(adj, 0.0)
        return Graph(adj)


def from_edges(n: int, edges: list[tuple[int, int]]) -> Graph:
    """Build an unweighted graph on ``n`` vertices from an edge list."""
    w = np.zeros((n, n))
    for i, j in edges:
        w[i, j] = w[j, i] = 1.0
    return Graph(w)


def cycle_graph(n: int) -> Graph:
    """The cycle ``C_n`` (``n >= 3``)."""
    if n < 3:
        raise ValueError("a cycle needs at least three vertices")
    return from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def complete_graph(n: int) -> Graph:
    """The complete graph ``K_n``."""
    return from_edges(n, [(i, j) for i in range(n) for j in range(i + 1, n)])


def petersen_graph() -> Graph:
    """The Petersen graph (10 vertices, 15 edges)."""
    outer = [(i, (i + 1) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return from_edges(10, outer + spokes + inner)


def paley_graph(q: int) -> Graph:
    """Paley graph on a prime ``q = 1 (mod 4)``; self-complementary with theta = sqrt(q)."""
    if q < 5 or q % 4 != 1 or any(q % p == 0 for p in range(2, int(q**0.5) + 1)):
        raise ValueError("q must be a prime congruent to 1 modulo 4")
    squares = {(x * x) % q for x in range(1, q)}
    return from_edges(q, [(i, j) for i in range(q) for j in range(i + 1, q)
                          if (j - i) % q in squares])


def random_graph(n: int, p: float, seed: int = 0, weighted: bool = False) -> Graph:
    """Erdos-Renyi ``G(n, p)``, optionally with integer weights in ``1..10``."""
    rng = np.random.default_rng(seed)
    mask = np.triu(rng.random((n, n)) < p, 1)
    values = rng.integers(1, 11, size=(n, n)) if weighted else np.ones((n, n))
    upper = np.where(mask, values, 0).astype(float)
    return Graph(upper + upper.T)


def strong_product(g: Graph, h: Graph) -> Graph:
    """Strong product, the graph operation underlying Shannon capacity."""
    a = (g.weights != 0) | np.eye(g.n, dtype=bool)
    b = (h.weights != 0) | np.eye(h.n, dtype=bool)
    adj = np.kron(a, b).astype(float)
    np.fill_diagonal(adj, 0.0)
    return Graph(adj)

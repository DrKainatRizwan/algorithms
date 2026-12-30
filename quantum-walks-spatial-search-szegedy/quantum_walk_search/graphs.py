"""Undirected graphs stored as compressed adjacency (arc) lists.

Every undirected edge ``{u, v}`` is represented by the two arcs ``(u, v)`` and
``(v, u)``.  Arcs leaving the same vertex are contiguous, which lets coin
operators act on slices of a flat state vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Graph:
    """A simple connected-or-not undirected graph in compressed sparse row form.

    Attributes:
        n: number of vertices.
        offsets: array of length ``n + 1``; arcs of ``u`` are ``offsets[u]:offsets[u+1]``.
        heads: head vertex of every arc.
        tails: tail vertex of every arc.
        reverse: index of the opposite arc for every arc (the flip-flop shift).
    """

    n: int
    offsets: np.ndarray = field(repr=False)
    heads: np.ndarray = field(repr=False)
    tails: np.ndarray = field(repr=False)
    reverse: np.ndarray = field(repr=False)

    @classmethod
    def from_edges(cls, n: int, edges: Iterable[tuple[int, int]]) -> "Graph":
        """Build a graph on ``n`` vertices; duplicate edges are merged."""
        arcs: set[tuple[int, int]] = set()
        for u, v in edges:
            if u == v:
                raise ValueError("self-loops are not supported")
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"edge ({u}, {v}) out of range")
            arcs.add((u, v))
            arcs.add((v, u))
        ordered = sorted(arcs)
        index = {arc: i for i, arc in enumerate(ordered)}
        tails = np.array([u for u, _ in ordered], dtype=np.int64)
        heads = np.array([v for _, v in ordered], dtype=np.int64)
        reverse = np.array([index[(v, u)] for u, v in ordered], dtype=np.int64)
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.add.at(offsets, tails + 1, 1)
        return cls(n, np.cumsum(offsets), heads, tails, reverse)

    @property
    def num_arcs(self) -> int:
        """Number of directed arcs (twice the number of edges)."""
        return int(self.heads.size)

    @property
    def degrees(self) -> np.ndarray:
        """Degree of every vertex."""
        return np.diff(self.offsets)

    def neighbours(self, u: int) -> np.ndarray:
        """Neighbours of ``u`` in increasing order."""
        return self.heads[self.offsets[u]:self.offsets[u + 1]]

    def adjacency(self) -> np.ndarray:
        """Dense adjacency matrix."""
        a = np.zeros((self.n, self.n))
        a[self.tails, self.heads] = 1.0
        return a

    def laplacian(self) -> np.ndarray:
        """Dense combinatorial Laplacian ``D - A``."""
        return np.diag(self.degrees.astype(float)) - self.adjacency()

    def adjacency_matvec(self, x: np.ndarray) -> np.ndarray:
        """Compute ``A @ x`` in ``O(m)`` time for real or complex ``x``."""
        values = x[self.heads]
        if np.iscomplexobj(values):
            real = np.bincount(self.tails, values.real, minlength=self.n)
            imag = np.bincount(self.tails, values.imag, minlength=self.n)
            return real + 1j * imag
        return np.bincount(self.tails, values, minlength=self.n)


def complete_graph(n: int) -> Graph:
    """The complete graph ``K_n``."""
    return Graph.from_edges(n, ((u, v) for u in range(n) for v in range(u + 1, n)))


def cycle_graph(n: int) -> Graph:
    """The cycle ``C_n`` (``n >= 3``)."""
    if n < 3:
        raise ValueError("a cycle needs at least three vertices")
    return Graph.from_edges(n, ((u, (u + 1) % n) for u in range(n)))


def path_graph(n: int) -> Graph:
    """The path ``P_n``."""
    return Graph.from_edges(n, ((u, u + 1) for u in range(n - 1)))


def hypercube_graph(dim: int) -> Graph:
    """The ``dim``-dimensional Boolean hypercube on ``2**dim`` vertices."""
    n = 1 << dim
    return Graph.from_edges(n, ((u, u ^ (1 << b)) for u in range(n) for b in range(dim)))


def torus_graph(shape: Sequence[int]) -> Graph:
    """Periodic grid with side lengths ``shape`` (each at least three)."""
    if any(s < 3 for s in shape):
        raise ValueError("every torus side must be at least three")
    n = int(np.prod(shape))
    edges = []
    for coord in product(*(range(s) for s in shape)):
        u = int(np.ravel_multi_index(coord, shape))
        for axis, side in enumerate(shape):
            nb = list(coord)
            nb[axis] = (nb[axis] + 1) % side
            edges.append((u, int(np.ravel_multi_index(nb, shape))))
    return Graph.from_edges(n, edges)

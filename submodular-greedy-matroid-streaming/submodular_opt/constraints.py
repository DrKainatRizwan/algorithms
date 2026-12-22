"""Independence systems: matroids used to constrain selections."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np


class Matroid(ABC):
    """A matroid on ``{0, .., n-1}`` described by an independence oracle."""

    def __init__(self, n: int) -> None:
        self.n = n

    @abstractmethod
    def is_independent(self, subset: Sequence[int]) -> bool:
        """Whether ``subset`` is independent."""

    def can_add(self, subset: Sequence[int], e: int) -> bool:
        """Whether an independent ``subset`` stays independent after adding ``e``."""
        return e not in subset and self.is_independent([*subset, e])

    def max_weight_basis(self, weights: np.ndarray) -> list[int]:
        """Rado-Edmonds greedy: a maximum-weight basis of the matroid.

        Elements of negative weight are still taken when they keep the set
        independent, so the result is always a basis.
        """
        basis: list[int] = []
        for e in np.argsort(-weights, kind="stable"):
            if self.can_add(basis, int(e)):
                basis.append(int(e))
        return basis


class UniformMatroid(Matroid):
    """Sets of size at most ``k``."""

    def __init__(self, n: int, k: int) -> None:
        super().__init__(n)
        self.k = k

    def is_independent(self, subset: Sequence[int]) -> bool:
        return len(set(subset)) == len(subset) <= self.k


class PartitionMatroid(Matroid):
    """At most ``capacity[b]`` elements from each block ``b``."""

    def __init__(self, blocks: Sequence[int], capacity: Sequence[int]) -> None:
        super().__init__(len(blocks))
        self.blocks = np.asarray(blocks, dtype=int)
        self.capacity = np.asarray(capacity, dtype=int)

    def is_independent(self, subset: Sequence[int]) -> bool:
        if len(set(subset)) != len(subset):
            return False
        used = np.bincount(self.blocks[list(subset)], minlength=len(self.capacity))
        return bool(np.all(used <= self.capacity))


class GraphicMatroid(Matroid):
    """Edge sets of a graph that contain no cycle (forests)."""

    def __init__(self, vertices: int, edges: Sequence[tuple[int, int]]) -> None:
        super().__init__(len(edges))
        self.vertices = vertices
        self.edges = list(edges)

    def is_independent(self, subset: Sequence[int]) -> bool:
        parent = list(range(self.vertices))

        def find(v: int) -> int:
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v

        for e in subset:
            a, b = (find(v) for v in self.edges[e])
            if a == b:
                return False
            parent[a] = b
        return True

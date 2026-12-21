"""Union-Find decoder of Delfosse and Nickerson.

Clusters grow in half-edge steps from every detection event.  A cluster stops
once it holds an even number of events or touches the boundary.  The fully
grown edges then form an erasure, which the peeling decoder solves in linear
time on a spanning forest.  Growth is unweighted: all edges have equal length.
"""

from __future__ import annotations

import numpy as np

from .graph import DecodingGraph


class UnionFindDecoder:
    """Almost-linear-time decoder for graph-like error models."""

    def __init__(self, graph: DecodingGraph) -> None:
        self.graph = graph

    def correction(self, syndrome: np.ndarray) -> list[int]:
        """Return indices of edges whose flips reproduce ``syndrome``."""
        events = [int(i) for i in np.flatnonzero(syndrome)]
        if not events:
            return []
        return self._peel(self._grow(events), events)

    def _grow(self, events: list[int]) -> list[int]:
        graph = self.graph
        size = graph.n_detectors + 1
        parent = list(range(size))
        members: dict[int, list[int]] = {u: [u] for u in events}
        odd = [False] * size
        touches = [False] * size
        touches[graph.boundary] = True
        for u in events:
            odd[u] = True

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        support = [0] * len(graph.edges)
        grown: list[int] = []
        while True:
            active = [r for r in members if odd[r] and not touches[r]]
            if not active:
                return grown
            fused: list[int] = []
            for root in active:
                for u in members[root]:
                    for _, index in graph.adjacency[u]:
                        if support[index] < 2:
                            support[index] += 1
                            if support[index] == 2:
                                fused.append(index)
            for index in fused:
                grown.append(index)
                a, b = find(graph.edges[index].u), find(graph.edges[index].v)
                if a == b:
                    continue
                list_a = members.pop(a, [a])
                list_b = members.pop(b, [b])
                if len(list_a) < len(list_b):
                    a, b, list_a, list_b = b, a, list_b, list_a
                parent[b] = a
                list_a.extend(list_b)
                members[a] = list_a
                odd[a] ^= odd[b]
                touches[a] = touches[a] or touches[b]

    def _peel(self, erasure: list[int], events: list[int]) -> list[int]:
        graph = self.graph
        local: dict[int, list[tuple[int, int]]] = {}
        for index in erasure:
            e = graph.edges[index]
            local.setdefault(e.u, []).append((e.v, index))
            local.setdefault(e.v, []).append((e.u, index))

        # Root trees at the boundary first so that it can absorb odd parity.
        roots = [graph.boundary] + list(local)
        visited: set[int] = set()
        order: list[tuple[int, int, int]] = []  # (child, parent, edge)
        for root in roots:
            if root in visited or root not in local:
                continue
            visited.add(root)
            stack = [root]
            while stack:
                u = stack.pop()
                for v, index in local[u]:
                    if v not in visited:
                        visited.add(v)
                        order.append((v, u, index))
                        stack.append(v)

        defect = set(events)
        chosen = []
        for child, parent, index in reversed(order):
            if child in defect:
                chosen.append(index)
                defect.remove(child)
                defect ^= {parent}
        return chosen

    def decode(self, syndrome: np.ndarray) -> bool:
        """Predict whether the faults flipped the logical observable."""
        flips = sum(self.graph.edges[i].flips_logical for i in self.correction(syndrome))
        return bool(flips % 2)

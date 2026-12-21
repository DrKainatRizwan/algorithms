"""Minimum-weight perfect matching decoder.

Every detection event must be paired with another event or with the boundary.
Writing ``b_i`` for the boundary distance and ``d_ij`` for the pair distance,
the cost of a pairing is ``sum(b_i) - sum(b_i + b_j - d_ij)`` over matched
pairs.  Minimum-weight matching with boundary is therefore a maximum-weight
matching on the events with gains ``b_i + b_j - d_ij``, and pairs with no
positive gain can be discarded, which splits the problem into small clusters.
"""

from __future__ import annotations

import numpy as np

from .blossom import max_weight_matching
from .graph import DecodingGraph

_SCALE = 1000


class MatchingDecoder:
    """Exact matching decoder (up to the integer rounding of edge weights)."""

    def __init__(self, graph: DecodingGraph) -> None:
        self.graph = graph
        self._cache: dict[int, tuple[list[int], list[bool]]] = {}

    def _paths(self, source: int) -> tuple[list[int], list[bool]]:
        if source not in self._cache:
            dist, parity = self.graph.shortest_paths(source)
            huge = 10**12
            scaled = [round(d * _SCALE) if d != float("inf") else huge for d in dist]
            self._cache[source] = (scaled, parity)
        return self._cache[source]

    def match(self, syndrome: np.ndarray) -> list[tuple[int, int]]:
        """Pair up detection events; a partner of ``graph.boundary`` is allowed."""
        events = [int(i) for i in np.flatnonzero(syndrome)]
        boundary = self.graph.boundary
        gains: dict[tuple[int, int], int] = {}
        neighbours: list[list[int]] = [[] for _ in events]
        for i, u in enumerate(events):
            dist_u = self._paths(u)[0]
            for j in range(i + 1, len(events)):
                v = events[j]
                gain = dist_u[boundary] + self._paths(v)[0][boundary] - dist_u[v]
                if gain > 0:
                    gains[i, j] = gain
                    neighbours[i].append(j)
                    neighbours[j].append(i)

        pairs: list[tuple[int, int]] = []
        seen = [False] * len(events)
        for start in range(len(events)):
            if seen[start]:
                continue
            seen[start] = True
            component = [start]
            for i in component:  # breadth-first; the list grows while iterating
                for j in neighbours[i]:
                    if not seen[j]:
                        seen[j] = True
                        component.append(j)
            local = {node: k for k, node in enumerate(component)}
            sub = {
                (local[i], local[j]): gains[i, j]
                for i in component
                for j in neighbours[i]
                if i < j
            }
            matched = max_weight_matching(len(component), sub)
            used = set()
            for a, b in matched:
                pairs.append((events[component[a]], events[component[b]]))
                used.update((a, b))
            pairs.extend(
                (events[node], boundary) for k, node in enumerate(component) if k not in used
            )
        return pairs

    def solution_weight(self, syndrome: np.ndarray) -> float:
        """Total weight of the minimum-weight correction."""
        return sum(self._paths(u)[0][v] for u, v in self.match(syndrome)) / _SCALE

    def decode(self, syndrome: np.ndarray) -> bool:
        """Predict whether the faults flipped the logical observable."""
        flip = False
        for u, v in self.match(syndrome):
            flip ^= self._paths(u)[1][v]
        return flip

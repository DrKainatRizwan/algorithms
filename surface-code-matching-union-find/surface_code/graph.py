"""Decoding graphs: detectors are vertices and elementary faults are edges.

A fault that trips only one detector is joined to a single virtual boundary
vertex with index ``n_detectors``.  Each edge records whether the fault flips
the logical observable, so a decoder only has to report a parity.  By the
code's symmetry, the X-error graph built here also describes Z errors.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .lattice import RotatedSurfaceCode


@dataclass(frozen=True)
class Edge:
    """An independent fault joining detectors ``u`` and ``v``."""

    u: int
    v: int
    probability: float
    flips_logical: bool

    @property
    def weight(self) -> float:
        """Log-likelihood weight ``log((1 - p) / p)``."""
        return math.log((1.0 - self.probability) / self.probability)


class DecodingGraph:
    """A graph-like error model with a single boundary vertex."""

    def __init__(self, n_detectors: int, edges: list[Edge]) -> None:
        for e in edges:
            if not 0.0 < e.probability <= 0.5:
                raise ValueError("edge probabilities must lie in (0, 0.5]")
        self.n_detectors = n_detectors
        self.boundary = n_detectors
        self.edges = edges
        self.adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n_detectors + 1)]
        for index, e in enumerate(edges):
            self.adjacency[e.u].append((e.v, index))
            self.adjacency[e.v].append((e.u, index))
        self.probabilities = np.array([e.probability for e in edges])
        self.logical_mask = np.array([e.flips_logical for e in edges], dtype=bool)
        self._incidence = np.zeros((n_detectors + 1, len(edges)), dtype=np.int64)
        for index, e in enumerate(edges):
            self._incidence[e.u, index] ^= 1
            self._incidence[e.v, index] ^= 1

    def sample(self, rng: np.random.Generator, shots: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw faults; return ``(detector_bits, logical_flips)`` per shot."""
        faults = rng.random((shots, len(self.edges))) < self.probabilities
        return self.detectors_of(faults), self.logical_of(faults)

    def detectors_of(self, faults: np.ndarray) -> np.ndarray:
        """Detector outcomes for a boolean fault array of shape ``(..., n_edges)``."""
        parity = faults.astype(np.int64) @ self._incidence[: self.n_detectors].T
        return (parity % 2).astype(np.uint8)

    def logical_of(self, faults: np.ndarray) -> np.ndarray:
        """Logical observable flipped by each fault pattern."""
        return (faults[..., self.logical_mask].sum(axis=-1) % 2).astype(bool)

    def shortest_paths(self, source: int) -> tuple[list[float], list[bool]]:
        """Dijkstra from ``source``, never routing *through* the boundary.

        Returns the distance to every vertex and the logical parity of the
        corresponding shortest path.
        """
        size = self.n_detectors + 1
        dist = [math.inf] * size
        parity = [False] * size
        dist[source] = 0.0
        queue = [(0.0, source)]
        while queue:
            d, u = heapq.heappop(queue)
            if d > dist[u] or (u == self.boundary and u != source):
                continue
            for v, index in self.adjacency[u]:
                candidate = d + self.edges[index].weight
                if candidate < dist[v] - 1e-12:
                    dist[v] = candidate
                    parity[v] = parity[u] ^ self.edges[index].flips_logical
                    heapq.heappush(queue, (candidate, v))
        return dist, parity


def _spatial_edges(code: RotatedSurfaceCode) -> list[tuple[int, int, bool]]:
    """For every data qubit: the Z checks it trips (boundary if only one)."""
    boundary = len(code.z_checks)
    result = []
    for q in range(code.n_qubits):
        rows = [int(r) for r in np.flatnonzero(code.hz[:, q])]
        if len(rows) == 1:
            rows.append(boundary)
        result.append((rows[0], rows[1], bool(code.logical_z[q])))
    return result


def code_capacity_graph(code: RotatedSurfaceCode, p: float) -> DecodingGraph:
    """Independent bit flips on data qubits with perfect syndrome readout.

    Edge ``q`` corresponds to data qubit ``q``.
    """
    edges = [Edge(u, v, p, flip) for u, v, flip in _spatial_edges(code)]
    return DecodingGraph(len(code.z_checks), edges)


def phenomenological_graph(
    code: RotatedSurfaceCode, p: float, q: float | None = None, rounds: int | None = None
) -> DecodingGraph:
    """Repeated noisy syndrome extraction.

    Each of ``rounds`` layers applies data flips with probability ``p`` and
    then reads every check with error probability ``q``.  A final perfect
    readout closes the history.  Detector ``t * m + a`` is the change of check
    ``a`` between rounds ``t - 1`` and ``t``.
    """
    q = p if q is None else q
    rounds = code.distance if rounds is None else rounds
    if rounds < 1:
        raise ValueError("rounds must be positive")
    m = len(code.z_checks)
    layers = rounds + 1
    boundary = m * layers
    edges: list[Edge] = []
    for t in range(rounds):
        for u, v, flip in _spatial_edges(code):
            edges.append(Edge(t * m + u, boundary if v == m else t * m + v, p, flip))
        for a in range(m):
            edges.append(Edge(t * m + a, (t + 1) * m + a, q, False))
    return DecodingGraph(boundary, edges)

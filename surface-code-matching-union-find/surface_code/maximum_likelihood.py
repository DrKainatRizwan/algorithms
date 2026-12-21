"""Exact maximum-likelihood decoding for small codes.

The joint distribution of (syndrome, logical flip) is a convolution of one
two-point distribution per fault.  Applying the faults one at a time to a
table of size ``2^(n_detectors + 1)`` computes it exactly in
``O(n_edges * 2^n_detectors)`` time.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .graph import DecodingGraph


class Decoder(Protocol):
    """Anything that maps a syndrome to a predicted logical flip."""

    def decode(self, syndrome: np.ndarray) -> bool: ...


class MaximumLikelihoodDecoder:
    """Optimal decoder, used as a reference for the heuristic ones."""

    def __init__(self, graph: DecodingGraph, max_detectors: int = 20) -> None:
        if graph.n_detectors > max_detectors:
            raise ValueError("graph too large for exact decoding")
        self.graph = graph
        n = graph.n_detectors
        table = np.zeros(1 << (n + 1))
        table[0] = 1.0
        states = np.arange(table.size)
        for e in graph.edges:
            mask = int(e.flips_logical) << n
            for node in (e.u, e.v):
                if node != graph.boundary:
                    mask ^= 1 << node
            table = (1 - e.probability) * table + e.probability * table[states ^ mask]
        # table[logical, syndrome]
        self.table = table.reshape(2, 1 << n)

    def _index(self, syndrome: np.ndarray) -> int:
        return sum(1 << int(i) for i in np.flatnonzero(syndrome))

    def decode(self, syndrome: np.ndarray) -> bool:
        """Return the more probable logical class given the syndrome."""
        column = self.table[:, self._index(syndrome)]
        return bool(column[1] > column[0])

    def logical_error_rate(self) -> float:
        """Exact failure probability of maximum-likelihood decoding."""
        return float(self.table.min(axis=0).sum())

    def failure_rate_of(self, decoder: Decoder) -> float:
        """Exact failure probability of another decoder on the same model."""
        n = self.graph.n_detectors
        total = 0.0
        for s in range(1 << n):
            syndrome = np.array([(s >> i) & 1 for i in range(n)], dtype=np.uint8)
            total += self.table[0 if decoder.decode(syndrome) else 1, s]
        return float(total)

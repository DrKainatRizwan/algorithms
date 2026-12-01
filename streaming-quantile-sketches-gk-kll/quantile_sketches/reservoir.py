"""Uniform and weighted reservoir sampling over a stream of unknown length."""

from __future__ import annotations

import heapq
import math
from typing import Any, Iterable

import numpy as np


class ReservoirR:
    """Vitter's Algorithm R: one random draw per item, O(n) time."""

    def __init__(self, k: int, seed: int = 0) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.n = 0
        self.sample: list[Any] = []
        self._rng = np.random.default_rng(seed)

    def update(self, item: Any) -> None:
        self.n += 1
        if len(self.sample) < self.k:
            self.sample.append(item)
        else:
            j = int(self._rng.integers(0, self.n))
            if j < self.k:
                self.sample[j] = item

    def extend(self, items: Iterable[Any]) -> None:
        for it in items:
            self.update(it)


class ReservoirL:
    """Li's Algorithm L: skips ahead geometrically, O(k (1 + log(n/k))) random draws."""

    def __init__(self, k: int, seed: int = 0) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.n = 0
        self.sample: list[Any] = []
        self.rng_calls = 0
        self._rng = np.random.default_rng(seed)
        self._w = 1.0
        self._next = 0  # index (0-based) of the next item to accept after fill

    def _u(self) -> float:
        self.rng_calls += 1
        return 1.0 - float(self._rng.random())  # in (0, 1]

    def _advance(self) -> None:
        self._w *= math.exp(math.log(self._u()) / self.k)
        denom = math.log1p(-self._w) if self._w < 1.0 else -1e-300
        skip = int(math.floor(math.log(self._u()) / denom))
        self._next += skip + 1

    def update(self, item: Any) -> None:
        idx = self.n
        self.n += 1
        if idx < self.k:
            self.sample.append(item)
            if idx == self.k - 1:
                self._next = idx
                self._advance()
            return
        if idx == self._next:
            self.sample[int(self._rng.integers(0, self.k))] = item
            self.rng_calls += 1
            self._advance()

    def extend(self, items: Iterable[Any]) -> None:
        for it in items:
            self.update(it)


class WeightedReservoir:
    """Efraimidis-Spirakis A-Res: keep the k items with the largest u**(1/w) keys."""

    def __init__(self, k: int, seed: int = 0) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.n = 0
        self._heap: list[tuple[float, int, Any]] = []
        self._rng = np.random.default_rng(seed)

    def update(self, item: Any, weight: float) -> None:
        if weight <= 0:
            raise ValueError("weight must be positive")
        u = 1.0 - float(self._rng.random())
        key = math.log(u) / weight  # monotone in u**(1/w); avoids underflow
        entry = (key, self.n, item)
        self.n += 1
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
        elif key > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)

    @property
    def sample(self) -> list[Any]:
        return [e[2] for e in sorted(self._heap, reverse=True)]

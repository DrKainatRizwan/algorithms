"""Exact (offline) quantile reference used as ground truth for the sketches."""

from __future__ import annotations

import bisect
import math
from typing import Iterable, Sequence


def rank_of(sorted_data: Sequence[float], x: float) -> int:
    """Number of items <= x in an already sorted sequence."""
    return bisect.bisect_right(sorted_data, x)


def quantile_of(sorted_data: Sequence[float], q: float) -> float:
    """Lower empirical quantile: the item of rank ceil(q * n) (at least 1)."""
    if not sorted_data:
        raise ValueError("empty data")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1]")
    n = len(sorted_data)
    r = min(n, max(1, math.ceil(q * n)))
    return sorted_data[r - 1]


class ExactQuantiles:
    """Stores every item; O(n) space, O(log n) amortised queries after sorting."""

    def __init__(self) -> None:
        self._items: list[float] = []
        self._sorted = True

    def update(self, x: float) -> None:
        if self._items and x < self._items[-1]:
            self._sorted = False
        self._items.append(float(x))

    def extend(self, xs: Iterable[float]) -> None:
        for x in xs:
            self.update(x)

    def _ensure(self) -> None:
        if not self._sorted:
            self._items.sort()
            self._sorted = True

    @property
    def n(self) -> int:
        return len(self._items)

    def rank(self, x: float) -> float:
        self._ensure()
        return float(rank_of(self._items, x))

    def quantile(self, q: float) -> float:
        self._ensure()
        return quantile_of(self._items, q)

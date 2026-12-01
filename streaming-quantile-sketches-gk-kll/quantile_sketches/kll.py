"""KLL sketch: randomised compactors with geometrically decreasing capacities.

Level h holds items of weight 2**h.  When the sketch exceeds its capacity the
lowest over-full level is sorted and a random half (odd or even positions) is
promoted to level h+1, doubling its weight.  Rank error is O(1/k) with high
probability using O(k) space (Karnin, Lang & Liberty, 2016).
"""

from __future__ import annotations

import bisect
import math

import numpy as np


class KLLSketch:
    """Mergeable randomised quantile sketch."""

    C = 2.0 / 3.0

    def __init__(self, k: int = 200, seed: int = 0) -> None:
        if k < 8:
            raise ValueError("k must be >= 8")
        self.k = k
        self.n = 0
        self._rng = np.random.default_rng(seed)
        self._levels: list[list[float]] = [[]]
        self._min = math.inf
        self._max = -math.inf

    # -- capacity bookkeeping -------------------------------------------------
    def _capacity(self, h: int) -> int:
        depth = len(self._levels) - 1 - h
        return max(2, int(math.ceil(self.k * self.C ** depth)))

    def _total_capacity(self) -> int:
        return sum(self._capacity(h) for h in range(len(self._levels)))

    @property
    def size(self) -> int:
        """Number of retained items."""
        return sum(len(l) for l in self._levels)

    @property
    def num_levels(self) -> int:
        return len(self._levels)

    # -- updates ----------------------------------------------------------------
    def update(self, x: float) -> None:
        x = float(x)
        self._levels[0].append(x)
        self.n += 1
        self._min = min(self._min, x)
        self._max = max(self._max, x)
        if self.size > self._total_capacity():
            self._compress()

    def extend(self, xs) -> None:
        for x in xs:
            self.update(x)

    def _compress(self) -> None:
        while self.size > self._total_capacity():
            for h in range(len(self._levels)):
                if len(self._levels[h]) >= self._capacity(h):
                    self._compact(h)
                    break
            else:  # pragma: no cover - defensive
                return

    def _compact(self, h: int) -> None:
        if h + 1 == len(self._levels):
            self._levels.append([])
        buf = sorted(self._levels[h])
        leftover: list[float] = []
        if len(buf) % 2 == 1:
            leftover = [buf.pop()]  # keep the largest odd item at this level
        offset = int(self._rng.integers(0, 2))
        self._levels[h + 1].extend(buf[offset::2])
        self._levels[h] = leftover

    # -- merge -------------------------------------------------------------------
    def merge(self, other: "KLLSketch") -> None:
        """Absorb another sketch (same k) in place."""
        if other.k != self.k:
            raise ValueError("cannot merge sketches with different k")
        while len(self._levels) < len(other._levels):
            self._levels.append([])
        for h, lv in enumerate(other._levels):
            self._levels[h].extend(lv)
        self.n += other.n
        self._min = min(self._min, other._min)
        self._max = max(self._max, other._max)
        self._compress()

    # -- queries -------------------------------------------------------------------
    def _weighted_items(self) -> tuple[list[float], list[int]]:
        pairs = sorted((x, 1 << h) for h, lv in enumerate(self._levels) for x in lv)
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def rank(self, x: float) -> float:
        """Estimated number of stream items <= x."""
        return float(sum((1 << h) * bisect.bisect_right(sorted(lv), x)
                         for h, lv in enumerate(self._levels)))

    def quantile(self, q: float) -> float:
        if self.n == 0:
            raise ValueError("empty sketch")
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        if q == 0.0:
            return self._min
        if q == 1.0:
            return self._max
        vals, wts = self._weighted_items()
        total = sum(wts)
        target = q * total
        acc = 0
        for v, w in zip(vals, wts):
            acc += w
            if acc >= target:
                return v
        return vals[-1]

    def cdf(self, points) -> list[float]:
        """Estimated CDF at each point, normalised by the retained weight."""
        total = sum((1 << h) * len(lv) for h, lv in enumerate(self._levels))
        return [self.rank(p) / total for p in points]

    def total_weight(self) -> int:
        return sum((1 << h) * len(lv) for h, lv in enumerate(self._levels))

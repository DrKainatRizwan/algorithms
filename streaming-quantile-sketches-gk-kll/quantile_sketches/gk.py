"""Greenwald-Khanna deterministic epsilon-approximate quantile summary.

The summary keeps tuples (v, g, delta) sorted by value v where
    rmin(i) = sum_{j<=i} g_j       (lower bound on the rank of v_i)
    rmax(i) = rmin(i) + delta_i    (upper bound on the rank of v_i)
and the invariant g_i + delta_i <= floor(2 * eps * n) guarantees every
rank query is answered within eps * n.
"""

from __future__ import annotations

import bisect
import math


class GKSketch:
    """Deterministic eps-approximate quantile summary (Greenwald & Khanna, 2001)."""

    def __init__(self, eps: float = 0.01) -> None:
        if not 0 < eps < 1:
            raise ValueError("eps must be in (0, 1)")
        self.eps = eps
        self.n = 0
        self._vals: list[float] = []
        self._g: list[int] = []
        self._d: list[int] = []
        self._period = max(1, int(1.0 / (2.0 * eps)))

    def __len__(self) -> int:
        return len(self._vals)

    @property
    def size(self) -> int:
        """Number of stored tuples."""
        return len(self._vals)

    def update(self, x: float) -> None:
        x = float(x)
        i = bisect.bisect_right(self._vals, x)
        if i == 0 or i == len(self._vals):
            delta = 0
        else:
            delta = max(0, math.floor(2 * self.eps * self.n) - 1)
        self._vals.insert(i, x)
        self._g.insert(i, 1)
        self._d.insert(i, delta)
        self.n += 1
        if self.n % self._period == 0:
            self.compress()

    def extend(self, xs) -> None:
        for x in xs:
            self.update(x)

    def compress(self) -> None:
        """Merge adjacent tuples while the capacity invariant allows it."""
        cap = math.floor(2 * self.eps * self.n)
        i = len(self._vals) - 2
        while i >= 1:  # never remove the minimum (index 0); max is kept as i+1 target
            if self._g[i] + self._g[i + 1] + self._d[i + 1] <= cap:
                self._g[i + 1] += self._g[i]
                del self._vals[i], self._g[i], self._d[i]
            i -= 1

    def _bounds(self) -> list[tuple[int, int]]:
        out, acc = [], 0
        for g, d in zip(self._g, self._d):
            acc += g
            out.append((acc, acc + d))
        return out

    def quantile(self, q: float) -> float:
        """Return a value whose true rank is within eps*n of ceil(q*n)."""
        if self.n == 0:
            raise ValueError("empty sketch")
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        r = min(self.n, max(1, math.ceil(q * self.n)))
        slack = self.eps * self.n
        best, best_err = 0, float("inf")
        for i, (lo, hi) in enumerate(self._bounds()):
            if r - lo <= slack and hi - r <= slack:
                return self._vals[i]
            err = max(r - lo, hi - r)
            if err < best_err:
                best, best_err = i, err
        return self._vals[best]

    def rank(self, x: float) -> float:
        """Estimate of #items <= x, within eps*n of the truth."""
        if self.n == 0:
            return 0.0
        i = bisect.bisect_right(self._vals, x) - 1
        if i < 0:
            return 0.0
        if i == len(self._vals) - 1:
            return float(self.n)
        bounds = self._bounds()
        lo = bounds[i][0]
        hi = bounds[i + 1][1] - 1
        return (lo + hi) / 2.0

    def min(self) -> float:
        return self._vals[0]

    def max(self) -> float:
        return self._vals[-1]

    def check_invariant(self) -> bool:
        """True when every tuple satisfies g + delta <= max(1, floor(2 eps n))."""
        cap = max(1, math.floor(2 * self.eps * self.n))
        return all(g + d <= cap for g, d in zip(self._g, self._d)) and sum(self._g) == self.n

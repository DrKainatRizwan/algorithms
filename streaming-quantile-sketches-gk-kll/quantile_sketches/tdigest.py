"""Merging t-digest with the k1 (arcsine) scale function.

Centroids near the tails are kept small so extreme quantiles (p99, p99.9) are
much more accurate than the median, at O(compression) memory (Dunning, 2019).
"""

from __future__ import annotations

import math


class TDigest:
    """Mergeable digest of (mean, weight) centroids."""

    def __init__(self, compression: float = 100.0, buffer_factor: int = 5) -> None:
        if compression < 10:
            raise ValueError("compression must be >= 10")
        self.delta = float(compression)
        self._buf_max = int(buffer_factor * compression)
        self._means: list[float] = []
        self._weights: list[float] = []
        self._buffer: list[tuple[float, float]] = []
        self.n = 0.0
        self._min = math.inf
        self._max = -math.inf

    # scale function k(q) and its inverse
    def _k(self, q: float) -> float:
        return self.delta / (2 * math.pi) * math.asin(2 * min(1.0, max(0.0, q)) - 1)

    def _k_inv(self, k: float) -> float:
        z = max(-math.pi / 2, min(math.pi / 2, 2 * math.pi * k / self.delta))
        return (math.sin(z) + 1) / 2

    def update(self, x: float, w: float = 1.0) -> None:
        x = float(x)
        self._buffer.append((x, float(w)))
        self.n += w
        self._min = min(self._min, x)
        self._max = max(self._max, x)
        if len(self._buffer) >= self._buf_max:
            self.compress()

    def extend(self, xs) -> None:
        for x in xs:
            self.update(x)

    def compress(self) -> None:
        """Fold the buffer into the centroid list using the scale-function limit."""
        items = sorted(list(zip(self._means, self._weights)) + self._buffer)
        self._buffer = []
        if not items:
            return
        total = sum(w for _, w in items)
        means: list[float] = []
        weights: list[float] = []
        cm, cw = items[0]
        w_so_far = 0.0
        q_limit = self._k_inv(self._k(0.0) + 1.0)
        for m, w in items[1:]:
            if (w_so_far + cw + w) / total <= q_limit:
                cm += (m - cm) * w / (cw + w)
                cw += w
            else:
                means.append(cm)
                weights.append(cw)
                w_so_far += cw
                q_limit = self._k_inv(self._k(w_so_far / total) + 1.0)
                cm, cw = m, w
        means.append(cm)
        weights.append(cw)
        self._means, self._weights = means, weights

    @property
    def size(self) -> int:
        """Number of centroids after folding pending points."""
        self.compress()
        return len(self._means)

    def merge(self, other: "TDigest") -> None:
        other.compress()
        for m, w in zip(other._means, other._weights):
            self._buffer.append((m, w))
        self.n += other.n
        self._min = min(self._min, other._min)
        self._max = max(self._max, other._max)
        self.compress()

    def cdf(self, x: float) -> float:
        """Estimated fraction of mass <= x, interpolating between centroid centres."""
        self.compress()
        if not self._means:
            raise ValueError("empty digest")
        if x < self._min:
            return 0.0
        if x >= self._max:
            return 1.0
        m, w, total = self._means, self._weights, self.n
        if len(m) == 1:
            return 0.5
        if x < m[0]:
            frac = (x - self._min) / (m[0] - self._min) if m[0] > self._min else 1.0
            return frac * (w[0] / 2) / total
        if x >= m[-1]:
            frac = (x - m[-1]) / (self._max - m[-1]) if self._max > m[-1] else 1.0
            return (total - w[-1] / 2 + frac * w[-1] / 2) / total
        acc = 0.0
        for i in range(len(m) - 1):
            if m[i] <= x < m[i + 1]:
                left = acc + w[i] / 2
                span = (w[i] + w[i + 1]) / 2
                frac = (x - m[i]) / (m[i + 1] - m[i]) if m[i + 1] > m[i] else 0.5
                return (left + frac * span) / total
            acc += w[i]
        return 1.0  # pragma: no cover

    def quantile(self, q: float) -> float:
        self.compress()
        if not self._means:
            raise ValueError("empty digest")
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must lie in [0, 1]")
        m, w, total = self._means, self._weights, self.n
        if q == 0.0:
            return self._min
        if q == 1.0:
            return self._max
        target = q * total
        if len(m) == 1:
            return m[0]
        if target < w[0] / 2:
            return self._min + (m[0] - self._min) * target / (w[0] / 2)
        acc = 0.0
        for i in range(len(m) - 1):
            centre = acc + w[i] / 2
            nxt = acc + w[i] + w[i + 1] / 2
            if target <= nxt:
                frac = (target - centre) / (nxt - centre)
                return m[i] + frac * (m[i + 1] - m[i])
            acc += w[i]
        centre = total - w[-1] / 2
        frac = (target - centre) / (w[-1] / 2)
        return m[-1] + min(1.0, frac) * (self._max - m[-1])

    def rank(self, x: float) -> float:
        return self.cdf(x) * self.n

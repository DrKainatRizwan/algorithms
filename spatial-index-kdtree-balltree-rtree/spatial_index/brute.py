"""Linear-scan reference index used as ground truth."""
from __future__ import annotations

import numpy as np

from .base import SpatialIndex
from .geometry import in_box_mask, sq_dists


class BruteForce(SpatialIndex):
    """O(n) per query; exact by construction."""

    def knn(self, q, k):
        q = self._check_q(q)
        self.stats.reset()
        d2 = sq_dists(self.points, q)
        self.stats.dist_evals = self.n
        k = min(k, self.n)
        order = np.lexsort((np.arange(self.n), d2))[:k]
        return [(float(np.sqrt(d2[i])), int(i)) for i in order]

    def radius(self, q, r):
        q = self._check_q(q)
        self.stats.reset()
        self.stats.dist_evals = self.n
        return np.flatnonzero(sq_dists(self.points, q) <= r * r).tolist()

    def range_query(self, lo, hi):
        self.stats.reset()
        self.stats.dist_evals = self.n
        return np.flatnonzero(in_box_mask(self.points, np.asarray(lo, float), np.asarray(hi, float))).tolist()

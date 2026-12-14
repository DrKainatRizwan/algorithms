"""Abstract interface shared by every spatial index."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .geometry import Stats


class SpatialIndex(ABC):
    """Common contract: kNN, radius and box range queries over a point set."""

    def __init__(self, points: np.ndarray) -> None:
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[0] == 0:
            raise ValueError("points must be a non-empty (n, d) array")
        self.points = pts
        self.n, self.dim = pts.shape
        self.stats = Stats()

    def _check_q(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.dim,):
            raise ValueError(f"query must have shape ({self.dim},)")
        return q

    @abstractmethod
    def knn(self, q: np.ndarray, k: int) -> list[tuple[float, int]]:
        """k nearest neighbours as sorted ``(distance, index)`` pairs."""

    @abstractmethod
    def radius(self, q: np.ndarray, r: float) -> list[int]:
        """Sorted indices of points within distance ``r`` of ``q``."""

    @abstractmethod
    def range_query(self, lo: np.ndarray, hi: np.ndarray) -> list[int]:
        """Sorted indices of points inside the closed box ``[lo, hi]``."""

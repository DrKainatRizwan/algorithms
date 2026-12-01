"""Feature constructors: one-hot and uniform tile coding."""
from __future__ import annotations

import numpy as np


def one_hot(index: int, size: int) -> np.ndarray:
    """Return the one-hot vector of length ``size``."""
    x = np.zeros(size)
    x[index] = 1.0
    return x


class TileCoder:
    """Several offset uniform grids over a bounded box.

    Each of ``n_tilings`` grids has ``bins`` cells per dimension (plus one
    extra cell so the offset grids cover the whole range).  A point
    activates exactly one cell per tiling, giving a binary feature vector
    with ``n_tilings`` ones - the standard linear representation for
    continuous control with eligibility traces.
    """

    def __init__(self, low: list[float], high: list[float],
                 bins: int = 8, n_tilings: int = 8) -> None:
        self.low = np.asarray(low, dtype=float)
        self.high = np.asarray(high, dtype=float)
        if self.low.shape != self.high.shape or np.any(self.high <= self.low):
            raise ValueError("invalid bounds")
        self.dim = len(self.low)
        self.bins = bins
        self.n_tilings = n_tilings
        self.cells_per_tiling = (bins + 1) ** self.dim
        self.size = self.cells_per_tiling * n_tilings
        # Asymmetric offsets (i / n, 3i / n style displacement vectors).
        disp = (2 * np.arange(self.dim) + 1)
        self.offsets = np.array(
            [(i * disp % n_tilings) / n_tilings for i in range(n_tilings)]
        )

    def active(self, point: tuple[float, ...] | np.ndarray) -> np.ndarray:
        """Indices of the active tiles (one per tiling)."""
        p = (np.asarray(point, dtype=float) - self.low) / (self.high - self.low)
        p = np.clip(p, 0.0, 1.0) * self.bins
        idx = np.empty(self.n_tilings, dtype=int)
        for k in range(self.n_tilings):
            cell = np.floor(p + self.offsets[k]).astype(int)
            cell = np.minimum(cell, self.bins)
            flat = 0
            for c in cell:
                flat = flat * (self.bins + 1) + int(c)
            idx[k] = k * self.cells_per_tiling + flat
        return idx

    def features(self, point: tuple[float, ...] | np.ndarray) -> np.ndarray:
        """Dense binary feature vector for ``point``."""
        x = np.zeros(self.size)
        x[self.active(point)] = 1.0
        return x

"""Problem instances: Euclidean travelling salesman and quadratic assignment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TSPInstance:
    """Symmetric Euclidean TSP given by city coordinates."""

    coords: np.ndarray

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=float)
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        self.dist = np.sqrt((diff ** 2).sum(-1))

    @property
    def n(self) -> int:
        return len(self.coords)

    @classmethod
    def random(cls, n: int, seed: int = 0) -> "TSPInstance":
        rng = np.random.default_rng(seed)
        return cls(rng.random((n, 2)) * 100.0)

    @classmethod
    def circle(cls, n: int, radius: float = 50.0) -> "TSPInstance":
        """Cities on a circle; the optimal tour is the polygon of length known in closed form."""
        ang = 2 * np.pi * np.arange(n) / n
        return cls(np.c_[radius * np.cos(ang), radius * np.sin(ang)])

    def tour_length(self, tour: np.ndarray) -> float:
        t = np.asarray(tour)
        return float(self.dist[t, np.roll(t, -1)].sum())

    def is_valid_tour(self, tour: np.ndarray) -> bool:
        return sorted(int(c) for c in tour) == list(range(self.n))

    def nearest_neighbour_tour(self, start: int = 0) -> np.ndarray:
        unvisited = np.ones(self.n, dtype=bool)
        tour = [start]
        unvisited[start] = False
        for _ in range(self.n - 1):
            d = np.where(unvisited, self.dist[tour[-1]], np.inf)
            nxt = int(np.argmin(d))
            tour.append(nxt)
            unvisited[nxt] = False
        return np.array(tour)


@dataclass
class QAPInstance:
    """Quadratic assignment: minimise sum_ij F[i,j] * D[p[i], p[j]]."""

    flow: np.ndarray
    dist: np.ndarray

    def __post_init__(self) -> None:
        self.flow = np.asarray(self.flow, dtype=float)
        self.dist = np.asarray(self.dist, dtype=float)

    @property
    def n(self) -> int:
        return len(self.flow)

    @classmethod
    def random(cls, n: int, seed: int = 0) -> "QAPInstance":
        """Grid locations with Manhattan distances and sparse, clustered flows."""
        rng = np.random.default_rng(seed)
        side = int(np.ceil(np.sqrt(n)))
        pts = np.array([(i // side, i % side) for i in range(n)])
        dist = np.abs(pts[:, None, :] - pts[None, :, :]).sum(-1).astype(float)
        flow = rng.integers(0, 10, (n, n)).astype(float)
        flow *= rng.random((n, n)) < 0.4
        flow = np.triu(flow, 1)
        flow = flow + flow.T
        return cls(flow, dist)

    def cost(self, perm: np.ndarray) -> float:
        p = np.asarray(perm)
        return float((self.flow * self.dist[np.ix_(p, p)]).sum())

    def swap_delta(self, perm: np.ndarray, r: int, s: int) -> float:
        """Cost change from exchanging the locations of facilities r and s (O(n))."""
        F, D, p = self.flow, self.dist, perm
        pr, ps = p[r], p[s]
        k = np.ones(self.n, dtype=bool)
        k[[r, s]] = False
        pk = p[k]
        d = (F[r, r] - F[s, s]) * (D[ps, ps] - D[pr, pr]) + (F[r, s] - F[s, r]) * (D[ps, pr] - D[pr, ps])
        d += ((F[k, r] - F[k, s]) * (D[pk, ps] - D[pk, pr])).sum()
        d += ((F[r, k] - F[s, k]) * (D[ps, pk] - D[pr, pk])).sum()
        return float(d)

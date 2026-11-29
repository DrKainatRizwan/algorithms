"""Benchmark multi-objective problems (all objectives minimised) with known Pareto fronts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Problem:
    """Box-constrained multi-objective problem.

    Attributes:
        name: identifier.
        n_var: number of decision variables.
        n_obj: number of objectives.
        lower, upper: variable bounds.
        evaluate: maps an (N, n_var) array to an (N, n_obj) array.
        front: maps a number of points to a sample of the true Pareto front.
    """

    name: str
    n_var: int
    n_obj: int
    lower: np.ndarray
    upper: np.ndarray
    evaluate: Callable[[np.ndarray], np.ndarray]
    front: Callable[[int], np.ndarray]


def zdt1(n_var: int = 30) -> Problem:
    """ZDT1: convex front f2 = 1 - sqrt(f1)."""

    def ev(x: np.ndarray) -> np.ndarray:
        f1 = x[:, 0]
        g = 1.0 + 9.0 * x[:, 1:].sum(axis=1) / (n_var - 1)
        return np.stack([f1, g * (1.0 - np.sqrt(f1 / g))], axis=1)

    def front(n: int) -> np.ndarray:
        f1 = np.linspace(0, 1, n)
        return np.stack([f1, 1 - np.sqrt(f1)], axis=1)

    return Problem("ZDT1", n_var, 2, np.zeros(n_var), np.ones(n_var), ev, front)


def zdt2(n_var: int = 30) -> Problem:
    """ZDT2: concave front f2 = 1 - f1^2."""

    def ev(x: np.ndarray) -> np.ndarray:
        f1 = x[:, 0]
        g = 1.0 + 9.0 * x[:, 1:].sum(axis=1) / (n_var - 1)
        return np.stack([f1, g * (1.0 - (f1 / g) ** 2)], axis=1)

    def front(n: int) -> np.ndarray:
        f1 = np.linspace(0, 1, n)
        return np.stack([f1, 1 - f1**2], axis=1)

    return Problem("ZDT2", n_var, 2, np.zeros(n_var), np.ones(n_var), ev, front)


def zdt3(n_var: int = 30) -> Problem:
    """ZDT3: disconnected front."""

    def ev(x: np.ndarray) -> np.ndarray:
        f1 = x[:, 0]
        g = 1.0 + 9.0 * x[:, 1:].sum(axis=1) / (n_var - 1)
        h = 1.0 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1)
        return np.stack([f1, g * h], axis=1)

    def front(n: int) -> np.ndarray:
        from .pareto import non_dominated_mask

        f1 = np.linspace(0, 0.852, 20 * n)
        pts = np.stack([f1, 1 - np.sqrt(f1) - f1 * np.sin(10 * np.pi * f1)], axis=1)
        pts = pts[non_dominated_mask(pts)]
        idx = np.linspace(0, len(pts) - 1, min(n, len(pts))).astype(int)
        return pts[idx]

    return Problem("ZDT3", n_var, 2, np.zeros(n_var), np.ones(n_var), ev, front)


def dtlz2(n_var: int = 12, n_obj: int = 3) -> Problem:
    """DTLZ2: the front is the positive orthant of the unit sphere."""
    k = n_var - n_obj + 1

    def ev(x: np.ndarray) -> np.ndarray:
        g = ((x[:, n_obj - 1:] - 0.5) ** 2).sum(axis=1)
        out = np.empty((x.shape[0], n_obj))
        for i in range(n_obj):
            f = 1.0 + g
            for j in range(n_obj - 1 - i):
                f = f * np.cos(x[:, j] * np.pi / 2)
            if i > 0:
                f = f * np.sin(x[:, n_obj - 1 - i] * np.pi / 2)
            out[:, i] = f
        return out

    def front(n: int) -> np.ndarray:
        rng = np.random.default_rng(0)
        v = np.abs(rng.normal(size=(n, n_obj)))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    assert k >= 1
    return Problem("DTLZ2", n_var, n_obj, np.zeros(n_var), np.ones(n_var), ev, front)

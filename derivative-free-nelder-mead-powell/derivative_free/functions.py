"""Standard test functions for benchmarking derivative-free optimisers."""
from __future__ import annotations

import numpy as np


def sphere(x: np.ndarray) -> float:
    return float(np.dot(x, x))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def ellipsoid(x: np.ndarray) -> float:
    n = len(x)
    w = 10.0 ** (3 * np.arange(n) / max(n - 1, 1))
    return float(np.sum(w * x**2))


def rastrigin(x: np.ndarray) -> float:
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


def powell_singular(x: np.ndarray) -> float:
    a, b, c, d = x[0], x[1], x[2], x[3]
    return float((a + 10 * b) ** 2 + 5 * (c - d) ** 2 + (b - 2 * c) ** 4 + 10 * (a - d) ** 4)


def beale(x: np.ndarray) -> float:
    a, b = x
    return float((1.5 - a + a * b) ** 2 + (2.25 - a + a * b**2) ** 2 + (2.625 - a + a * b**3) ** 2)


def noisy(f, sigma: float, seed: int):
    """Return ``f`` corrupted with reproducible additive Gaussian noise."""
    rng = np.random.default_rng(seed)
    return lambda x: f(x) + sigma * rng.standard_normal()


def l1_norm(x: np.ndarray) -> float:
    """Non-smooth convex test function."""
    return float(np.sum(np.abs(x)))


# name -> (function, dimension, start, known minimiser)
PROBLEMS = {
    "sphere": (sphere, 5, np.full(5, 3.0), np.zeros(5)),
    "ellipsoid": (ellipsoid, 5, np.full(5, 2.0), np.zeros(5)),
    "rosenbrock2": (rosenbrock, 2, np.array([-1.2, 1.0]), np.ones(2)),
    "rosenbrock4": (rosenbrock, 4, np.array([-1.2, 1.0, -1.2, 1.0]), np.ones(4)),
    "powell4": (powell_singular, 4, np.array([3.0, -1.0, 0.0, 1.0]), np.zeros(4)),
    "beale": (beale, 2, np.array([1.0, 1.0]), np.array([3.0, 0.5])),
}

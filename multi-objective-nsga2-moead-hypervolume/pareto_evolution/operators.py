"""Real-coded variation operators: simulated binary crossover and polynomial mutation."""
from __future__ import annotations

import numpy as np


def sbx_crossover(p1: np.ndarray, p2: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                  rng: np.random.Generator, eta: float = 15.0, prob: float = 0.9
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Simulated binary crossover on row-aligned parent arrays; returns two children arrays."""
    n, d = p1.shape
    u = rng.random((n, d))
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    do = (rng.random((n, 1)) < prob) & (rng.random((n, d)) < 0.5)
    c1 = np.where(do, c1, p1)
    c2 = np.where(do, c2, p2)
    return np.clip(c1, lower, upper), np.clip(c2, lower, upper)


def polynomial_mutation(x: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                        rng: np.random.Generator, eta: float = 20.0,
                        prob: float | None = None) -> np.ndarray:
    """Deb's polynomial mutation with per-variable probability (default 1/n_var)."""
    n, d = x.shape
    pm = 1.0 / d if prob is None else prob
    u = rng.random((n, d))
    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1,
                     1 - (2 * (1 - u)) ** (1 / (eta + 1)))
    mask = rng.random((n, d)) < pm
    y = x + mask * delta * (upper - lower)
    return np.clip(y, lower, upper)

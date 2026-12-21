"""Monte-Carlo logical error rates and finite-size threshold fits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .graph import DecodingGraph
from .maximum_likelihood import Decoder


@dataclass(frozen=True)
class Estimate:
    """Outcome of a Monte-Carlo run."""

    failures: int
    shots: int

    @property
    def rate(self) -> float:
        return self.failures / self.shots

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.failures, self.shots)


def wilson_interval(failures: int, shots: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if shots <= 0 or not 0 <= failures <= shots:
        raise ValueError("need 0 <= failures <= shots and shots > 0")
    p = failures / shots
    denom = 1 + z * z / shots
    centre = (p + z * z / (2 * shots)) / denom
    half = z * math.sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def estimate_logical_error(
    graph: DecodingGraph, decoder: Decoder, shots: int, seed: int = 0
) -> Estimate:
    """Sample fault histories and count decoding failures."""
    rng = np.random.default_rng(seed)
    syndromes, flips = graph.sample(rng, shots)
    failures = sum(decoder.decode(s) != bool(f) for s, f in zip(syndromes, flips))
    return Estimate(int(failures), shots)


@dataclass(frozen=True)
class ThresholdFit:
    """Parameters of the scaling ansatz ``P = A + Bx + Cx^2``."""

    threshold: float
    nu: float
    coefficients: tuple[float, float, float]
    residual: float


def fit_threshold(
    distances: np.ndarray,
    error_rates: np.ndarray,
    logical_rates: np.ndarray,
    weights: np.ndarray | None = None,
) -> ThresholdFit:
    """Fit ``x = (p - p_th) d^(1/nu)`` by nested grid refinement.

    For fixed ``(p_th, nu)`` the polynomial coefficients are linear least
    squares, so only two parameters need searching.
    """
    d = np.asarray(distances, dtype=float)
    p = np.asarray(error_rates, dtype=float)
    y = np.asarray(logical_rates, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    if len(np.unique(d)) < 2 or len(np.unique(p)) < 3:
        raise ValueError("need at least two distances and three error rates")

    lo_p, hi_p, lo_nu, hi_nu = p.min(), p.max(), 0.5, 3.0
    best: ThresholdFit | None = None
    for _ in range(4):
        grid_p = np.linspace(lo_p, hi_p, 25)
        grid_nu = np.linspace(lo_nu, hi_nu, 25)
        for pth in grid_p:
            for nu in grid_nu:
                x = (p - pth) * d ** (1 / nu)
                design = np.stack([np.ones_like(x), x, x * x], axis=1) * w[:, None]
                coeffs = np.linalg.lstsq(design, y * w, rcond=None)[0]
                residual = float(np.sum((design @ coeffs - y * w) ** 2))
                if best is None or residual < best.residual:
                    a, b, c = (float(v) for v in coeffs)
                    best = ThresholdFit(float(pth), float(nu), (a, b, c), residual)
        assert best is not None
        step_p, step_nu = grid_p[1] - grid_p[0], grid_nu[1] - grid_nu[0]
        lo_p, hi_p = best.threshold - step_p, best.threshold + step_p
        lo_nu, hi_nu = max(0.3, best.nu - step_nu), best.nu + step_nu
    assert best is not None
    return best

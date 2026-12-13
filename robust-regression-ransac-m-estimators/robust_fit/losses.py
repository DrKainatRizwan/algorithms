"""Robust loss functions: rho, psi (influence) and IRLS weight w(u)=psi(u)/u."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Array = np.ndarray


def mad_scale(r: Array) -> float:
    """Normalised median absolute deviation (consistent for Gaussian noise)."""
    r = np.asarray(r, dtype=float)
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


@dataclass(frozen=True)
class Loss:
    """A robust loss with tuning constant ``c`` (in units of the residual scale)."""
    name: str
    c: float
    rho: Callable[[Array], Array]
    psi: Callable[[Array], Array]
    weight: Callable[[Array], Array]
    redescending: bool


def huber(c: float = 1.345) -> Loss:
    """Huber: quadratic for |u|<=c, linear beyond. 95% efficiency at c=1.345."""
    rho = lambda u: np.where(np.abs(u) <= c, 0.5 * u**2, c * np.abs(u) - 0.5 * c**2)
    psi = lambda u: np.clip(u, -c, c)
    w = lambda u: np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-300))
    return Loss("huber", c, rho, psi, w, False)


def tukey(c: float = 4.685) -> Loss:
    """Tukey bisquare: redescends to exactly zero beyond ``c``."""
    def rho(u):
        a = np.minimum(np.abs(u) / c, 1.0)
        return (c**2 / 6.0) * (1 - (1 - a**2) ** 3)
    psi = lambda u: np.where(np.abs(u) < c, u * (1 - (u / c) ** 2) ** 2, 0.0)
    w = lambda u: np.where(np.abs(u) < c, (1 - (u / c) ** 2) ** 2, 0.0)
    return Loss("tukey", c, rho, psi, w, True)


def cauchy(c: float = 2.385) -> Loss:
    """Cauchy / Lorentzian loss (slowly redescending)."""
    rho = lambda u: (c**2 / 2) * np.log1p((u / c) ** 2)
    psi = lambda u: u / (1 + (u / c) ** 2)
    w = lambda u: 1.0 / (1 + (u / c) ** 2)
    return Loss("cauchy", c, rho, psi, w, True)


def welsch(c: float = 2.985) -> Loss:
    """Welsch (Leclerc) loss with Gaussian-shaped weights."""
    rho = lambda u: (c**2 / 2) * (1 - np.exp(-((u / c) ** 2)))
    psi = lambda u: u * np.exp(-((u / c) ** 2))
    w = lambda u: np.exp(-((u / c) ** 2))
    return Loss("welsch", c, rho, psi, w, True)


LOSSES: dict[str, Callable[..., Loss]] = {
    "huber": huber, "tukey": tukey, "cauchy": cauchy, "welsch": welsch,
}

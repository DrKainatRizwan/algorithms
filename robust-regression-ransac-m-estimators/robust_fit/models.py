"""Minimal-sample models usable with the generic RANSAC driver."""
from __future__ import annotations

import numpy as np

Array = np.ndarray


def fit_line_total(P: Array) -> Array:
    """Total-least-squares line ``a x + b y + c = 0`` with ``a^2+b^2=1``.

    Works for 2 or more points (vertical lines included).
    """
    P = np.asarray(P, float)
    m = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - m)
    a, b = vt[-1]
    return np.array([a, b, -(a * m[0] + b * m[1])])


def line_residuals(model: Array, P: Array) -> Array:
    """Orthogonal distances to the line returned by :func:`fit_line_total`."""
    return np.abs(P @ model[:2] + model[2])


def fit_circle(P: Array) -> Array:
    """Algebraic (Kasa) circle fit; exact through 3 non-collinear points.

    Returns ``[cx, cy, r]`` (``r = nan`` if degenerate).
    """
    P = np.asarray(P, float)
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P**2).sum(axis=1)
    if len(P) == 3 and abs(np.linalg.det(A)) < 1e-12:
        return np.array([np.nan, np.nan, np.nan])
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    return np.array([sol[0], sol[1], np.sqrt(r2) if r2 > 0 else np.nan])


def circle_residuals(model: Array, P: Array) -> Array:
    """Radial distance of each point from the circle."""
    if np.isnan(model).any():
        return np.full(len(P), np.inf)
    return np.abs(np.hypot(P[:, 0] - model[0], P[:, 1] - model[1]) - model[2])

"""Feasible sets described by linear minimisation oracles (LMOs).

A domain exposes ``lmo(g)`` returning ``(key, atom)`` where ``atom`` minimises
``<g, v>`` over the set.  Domains whose points are convex combinations of a
finite atom set (simplex, l1 ball) additionally expose a hashable ``key`` so
that active-set methods (away-step / pairwise FW) can track the weights.
"""
from __future__ import annotations

from typing import Hashable

import numpy as np


class AtomDomain:
    """Base class: a compact convex set accessed through its LMO."""

    finite_atoms = False  # True if active-set variants are supported

    def lmo(self, g: np.ndarray) -> tuple[Hashable, np.ndarray]:
        raise NotImplementedError

    def start(self, shape: tuple[int, ...] | int) -> np.ndarray:
        """A feasible starting point (an atom)."""
        return self.lmo(np.zeros(shape))[1]

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        raise NotImplementedError


class Simplex(AtomDomain):
    """Probability simplex scaled by ``radius``: x >= 0, sum x = radius."""

    finite_atoms = True

    def __init__(self, radius: float = 1.0) -> None:
        self.radius = float(radius)

    def lmo(self, g):
        i = int(np.argmin(g))
        v = np.zeros_like(g, dtype=float)
        v[i] = self.radius
        return i, v

    def contains(self, x, tol=1e-9):
        return bool(x.min() >= -tol and abs(x.sum() - self.radius) <= tol * max(1, self.radius))


class L1Ball(AtomDomain):
    """{x : ||x||_1 <= radius}; atoms are +-radius * e_i."""

    finite_atoms = True

    def __init__(self, radius: float = 1.0) -> None:
        self.radius = float(radius)

    def lmo(self, g):
        i = int(np.argmax(np.abs(g)))
        s = -1 if g[i] > 0 else 1
        v = np.zeros_like(g, dtype=float)
        v[i] = s * self.radius
        return (i, s), v

    def contains(self, x, tol=1e-9):
        return bool(np.abs(x).sum() <= self.radius + tol)


class L2Ball(AtomDomain):
    """Euclidean ball of given radius (strongly convex: FW can converge faster)."""

    def __init__(self, radius: float = 1.0) -> None:
        self.radius = float(radius)

    def lmo(self, g):
        n = np.linalg.norm(g)
        v = np.zeros_like(g, dtype=float) if n == 0 else -self.radius * g / n
        return "ball", v

    def contains(self, x, tol=1e-9):
        return bool(np.linalg.norm(x) <= self.radius + tol)


class Box(AtomDomain):
    """Axis-aligned box [lo, hi]; the LMO picks a corner."""

    def __init__(self, lo: float | np.ndarray, hi: float | np.ndarray) -> None:
        self.lo, self.hi = lo, hi

    def lmo(self, g):
        v = np.where(g > 0, self.lo, self.hi).astype(float)
        return "box", v

    def contains(self, x, tol=1e-9):
        return bool(np.all(x >= self.lo - tol) and np.all(x <= self.hi + tol))


def top_singular_pair(m: np.ndarray, iters: int = 200, tol: float = 1e-12,
                      seed: int = 0) -> tuple[float, np.ndarray, np.ndarray]:
    """Leading singular triplet of ``m`` by power iteration on ``m^T m``."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(m.shape[1])
    v /= np.linalg.norm(v)
    sigma = 0.0
    for _ in range(iters):
        w = m.T @ (m @ v)
        nw = np.linalg.norm(w)
        if nw == 0:
            return 0.0, np.zeros(m.shape[0]), v
        v = w / nw
        new = np.linalg.norm(m @ v)
        if abs(new - sigma) <= tol * max(1.0, new):
            sigma = new
            break
        sigma = new
    u = m @ v
    nu = np.linalg.norm(u)
    u = u / nu if nu > 0 else u
    return float(sigma), u, v


class NuclearBall(AtomDomain):
    """{X : ||X||_* <= radius}; the LMO needs only the top singular pair."""

    def __init__(self, radius: float = 1.0, power_iters: int = 200) -> None:
        self.radius = float(radius)
        self.power_iters = power_iters

    def lmo(self, g):
        _, u, v = top_singular_pair(g, self.power_iters)
        return "nuc", -self.radius * np.outer(u, v)

    def contains(self, x, tol=1e-9):
        return bool(np.linalg.svd(x, compute_uv=False).sum() <= self.radius + tol)

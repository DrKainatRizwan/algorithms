"""Frank-Wolfe, away-step Frank-Wolfe and pairwise Frank-Wolfe."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .domains import AtomDomain


@dataclass
class FWResult:
    """Outcome of a run: final iterate and per-iteration traces."""
    x: np.ndarray
    values: list[float] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)
    active: int = 0  # number of atoms in the final active set (0 if untracked)
    iterations: int = 0


def _step(obj, x, d, gmax, rule, k):
    if rule == "open":
        return min(2.0 / (k + 2.0), gmax)
    if rule == "line":
        return obj.line_search(x, d, gmax)
    raise ValueError(f"unknown step rule {rule!r}")


def frank_wolfe(obj, domain: AtomDomain, x0: np.ndarray,
                iters: int = 200, step: str = "line", tol: float = 1e-10) -> FWResult:
    """Vanilla Frank-Wolfe (Frank & Wolfe 1956; Jaggi 2013).

    ``step`` is ``"open"`` (2/(k+2)) or ``"line"`` (exact/golden-section search).
    Stops when the Frank-Wolfe gap <g, x - s> falls below ``tol``.
    """
    x = x0.copy()
    res = FWResult(x)
    for k in range(iters):
        g = obj.grad(x)
        _, s = domain.lmo(g)
        gap = float(g @ (x - s)) if g.ndim == 1 else float((g * (x - s)).sum())
        res.values.append(obj.value(x))
        res.gaps.append(gap)
        if gap <= tol:
            break
        d = s - x
        x = x + _step(obj, x, d, 1.0, step, k) * d
    res.x, res.iterations = x, len(res.gaps)
    return res


def _dot(g, v):
    return float((g * v).sum())


class _ActiveSet:
    """Convex-combination weights over discovered atoms."""

    def __init__(self) -> None:
        self.w: dict = {}
        self.atoms: dict = {}

    def add(self, key, atom, amount):
        self.w[key] = self.w.get(key, 0.0) + amount
        self.atoms[key] = atom

    def drop_tiny(self, eps=1e-14):
        for k in [k for k, v in self.w.items() if v <= eps]:
            del self.w[k], self.atoms[k]

    def away(self, g):
        key = max(self.w, key=lambda k: _dot(g, self.atoms[k]))
        return key, self.atoms[key]


def _init_active(domain: AtomDomain, x0, shape):
    if not domain.finite_atoms:
        raise ValueError("active-set variants need a finite-atom domain")
    key, atom = domain.lmo(np.zeros(shape) if x0 is None else x0 * 0)
    act = _ActiveSet()
    act.add(key, atom, 1.0)
    return act, atom.copy()


def away_step_fw(obj, domain: AtomDomain, shape: int, iters: int = 200,
                 step: str = "line", tol: float = 1e-10) -> FWResult:
    """Away-step Frank-Wolfe (Wolfe 1970; Guélat & Marcotte 1986).

    Chooses between a toward step to the LMO atom and an away step that removes
    weight from the worst active atom; gives linear convergence on polytopes
    for strongly convex objectives (Lacoste-Julien & Jaggi 2015).
    """
    act, x = _init_active(domain, None, shape)
    res = FWResult(x)
    for k in range(iters):
        g = obj.grad(x)
        key_s, s = domain.lmo(g)
        key_v, v = act.away(g)
        gap = _dot(g, x - s)
        res.values.append(obj.value(x))
        res.gaps.append(gap)
        if gap <= tol:
            break
        if gap >= _dot(g, v - x):  # toward step
            d, gmax = s - x, 1.0
            kind = "toward"
        else:
            wv = act.w[key_v]
            d, gmax = x - v, wv / (1.0 - wv) if wv < 1.0 else 0.0
            kind = "away"
        if gmax <= 0:
            break
        gamma = _step(obj, x, d, gmax, step, k)
        x = x + gamma * d
        if kind == "toward":
            for kk in act.w:
                act.w[kk] *= 1 - gamma
            act.add(key_s, s, gamma)
        else:
            for kk in act.w:
                act.w[kk] *= 1 + gamma
            act.w[key_v] -= gamma
        act.drop_tiny()
    res.x, res.active, res.iterations = x, len(act.w), len(res.gaps)
    return res


def pairwise_fw(obj, domain: AtomDomain, shape: int, iters: int = 200,
                step: str = "line", tol: float = 1e-10) -> FWResult:
    """Pairwise Frank-Wolfe: move mass directly from the away atom to the FW atom."""
    act, x = _init_active(domain, None, shape)
    res = FWResult(x)
    for k in range(iters):
        g = obj.grad(x)
        key_s, s = domain.lmo(g)
        key_v, v = act.away(g)
        gap = _dot(g, x - s)
        res.values.append(obj.value(x))
        res.gaps.append(gap)
        if gap <= tol:
            break
        d, gmax = s - v, act.w[key_v]
        gamma = _step(obj, x, d, gmax, step, k)
        x = x + gamma * d
        act.w[key_v] -= gamma
        act.add(key_s, s, gamma)
        act.drop_tiny()
    res.x, res.active, res.iterations = x, len(act.w), len(res.gaps)
    return res

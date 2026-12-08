"""Lie-Trotter, Strang and Suzuki product formulas as explicit gate schedules.

A *schedule* is a list of ``(term_index, c)`` pairs meaning "apply
``exp(-i c * dt * h_j * P_j)``".  One Trotter step of length ``dt`` is a
schedule; ``r`` steps repeat it.  Building schedules symbolically (instead of
multiplying matrices) lets us count rotations exactly and reuse the same
machinery for every order.
"""
from __future__ import annotations

import numpy as np

from .pauli import PauliSum

Schedule = list[tuple[int, float]]


def term_order(h: PauliSum, ordering: str = "given", rng: np.random.Generator | None = None) -> list[int]:
    """Permutation of term indices.

    ``given``: as stored; ``magnitude``: descending ``|h_j|``; ``grouped``:
    commuting groups kept adjacent; ``random``: uniform shuffle (needs ``rng``).
    """
    m = len(h)
    if ordering == "given":
        return list(range(m))
    if ordering == "magnitude":
        return sorted(range(m), key=lambda j: -abs(h.terms[j][0]))
    if ordering == "grouped":
        return [j for g in h.commuting_groups() for j in g]
    if ordering == "random":
        if rng is None:
            raise ValueError("random ordering needs an rng")
        return [int(j) for j in rng.permutation(m)]
    raise ValueError(f"unknown ordering {ordering!r}")


def merge_adjacent(schedule: Schedule) -> Schedule:
    """Fuse consecutive rotations about the same term (they simply add)."""
    out: Schedule = []
    for j, c in schedule:
        if out and out[-1][0] == j:
            out[-1] = (j, out[-1][1] + c)
        else:
            out.append((j, c))
    return out


def suzuki_coefficient(k: int) -> float:
    """``p_k = 1 / (4 - 4^{1/(2k-1)})`` from Suzuki's fractal recursion."""
    return 1.0 / (4.0 - 4.0 ** (1.0 / (2 * k - 1)))


def _scale(schedule: Schedule, s: float) -> Schedule:
    return [(j, c * s) for j, c in schedule]


def step_schedule(order: int, perm: list[int]) -> Schedule:
    """One step of the order-``order`` Suzuki formula (1 or an even number)."""
    if order == 1:
        return [(j, 1.0) for j in perm]
    if order == 2:
        half = [(j, 0.5) for j in perm]
        return half + half[::-1]
    if order < 2 or order % 2:
        raise ValueError("order must be 1 or a positive even integer")
    k = order // 2
    p = suzuki_coefficient(k)
    lower = step_schedule(order - 2, perm)
    return (_scale(lower, p) * 2 + _scale(lower, 1 - 4 * p) + _scale(lower, p) * 2)


def apply_schedule(h: PauliSum, psi: np.ndarray, schedule: Schedule, dt: float) -> np.ndarray:
    """Apply a schedule of Pauli rotations to ``psi`` (vector or column block)."""
    out = psi.astype(complex)
    for j, c in schedule:
        coef, pauli = h.terms[j]
        out = pauli.rotate(out, c * dt * coef)
    return out


def evolve(h: PauliSum, psi: np.ndarray, t: float, steps: int, order: int = 2,
           ordering: str = "given", seed: int | None = None, merge: bool = True) -> np.ndarray:
    """Approximate ``exp(-iHt) psi`` with ``steps`` Trotter steps.

    With ``ordering="random"`` a fresh permutation is drawn every step (the
    randomised first-order scheme of Childs, Ostrander and Su).
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    dt = t / steps
    rng = np.random.default_rng(seed)
    out = psi.astype(complex)
    fixed = None
    if ordering != "random":
        fixed = step_schedule(order, term_order(h, ordering))
        if merge:
            fixed = merge_adjacent(fixed)
    for _ in range(steps):
        sched = fixed
        if sched is None:
            sched = step_schedule(order, term_order(h, "random", rng))
            if merge:
                sched = merge_adjacent(sched)
        out = apply_schedule(h, out, sched, dt)
    return out


def trotter_unitary(h: PauliSum, t: float, steps: int, order: int = 2,
                    ordering: str = "given", seed: int | None = None) -> np.ndarray:
    """Dense unitary of the product formula (small ``n`` only)."""
    eye = np.eye(1 << h.n, dtype=complex)
    return evolve(h, eye, t, steps, order, ordering, seed)


def rotations_per_step(h: PauliSum, order: int, ordering: str = "given") -> int:
    """Number of Pauli rotations in one step after merging."""
    return len(merge_adjacent(step_schedule(order, term_order(h, ordering, np.random.default_rng(0)))))


def total_rotations(h: PauliSum, order: int, steps: int, ordering: str = "given") -> int:
    """Gate cost of the whole evolution (adjacent steps are not fused)."""
    return steps * rotations_per_step(h, order, ordering)

"""Error measurement, rigorous bounds and cost-to-accuracy searches."""
from __future__ import annotations

import numpy as np

from .exact import exact_unitary
from .pauli import PauliSum
from .product_formulas import total_rotations, trotter_unitary


def operator_error(approx: np.ndarray, exact: np.ndarray) -> float:
    """Spectral norm ``|| approx - exact ||``."""
    return float(np.linalg.norm(approx - exact, 2))


def infidelity(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))


def fit_order(steps: list[int], errors: list[float]) -> float:
    """Empirical convergence order: ``-slope`` of ``log(error)`` vs ``log(steps)``."""
    s = np.polyfit(np.log(steps), np.log(errors), 1)[0]
    return float(-s)


def first_order_bound(h: PauliSum, t: float, steps: int) -> float:
    """``(t^2 / 2r) sum_{j<k} ||[H_j, H_k]||`` for Lie-Trotter (Childs et al. 2021)."""
    return t * t / (2.0 * steps) * h.commutator_sum()


def loose_first_order_bound(h: PauliSum, t: float, steps: int) -> float:
    """Commutator-free bound ``(t^2/2r) * (sum |h_j|)^2``, valid but weaker."""
    return t * t / (2.0 * steps) * h.one_norm ** 2


def convergence_table(h: PauliSum, t: float, steps_list: list[int], order: int,
                      ordering: str = "given") -> list[tuple[int, float, int]]:
    """Rows of ``(steps, operator error, rotation count)``."""
    ex = exact_unitary(h, t)
    return [(r, operator_error(trotter_unitary(h, t, r, order, ordering), ex),
             total_rotations(h, order, r, ordering)) for r in steps_list]


def steps_for_error(h: PauliSum, t: float, eps: float, order: int,
                    ordering: str = "given", max_steps: int = 1 << 14) -> int:
    """Smallest step count whose operator error is below ``eps`` (doubling + bisection).

    Error is not strictly monotone in ``r`` for tiny ``r``, so the bisection
    result is verified and nudged upward if needed.
    """
    ex = exact_unitary(h, t)

    def err(r: int) -> float:
        return operator_error(trotter_unitary(h, t, r, order, ordering), ex)

    hi = 1
    while err(hi) > eps:
        hi *= 2
        if hi > max_steps:
            raise RuntimeError("target accuracy not reached")
    lo = max(1, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if err(mid) <= eps:
            hi = mid
        else:
            lo = mid + 1
    return hi

"""Cryptographic properties of Boolean functions derived from their spectra."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transforms import (anf, autocorrelation, num_vars, popcount_table,
                         walsh_spectrum)


def algebraic_degree(tt: np.ndarray) -> int:
    """Degree of the ANF (degree of the zero function is defined as 0)."""
    n = num_vars(tt)
    c = anf(tt)
    nz = np.nonzero(c)[0]
    if len(nz) == 0:
        return 0
    return int(popcount_table(n)[nz].max())


def is_balanced(tt: np.ndarray) -> bool:
    return int(np.sum(tt)) * 2 == len(tt)


def nonlinearity(tt: np.ndarray) -> int:
    """Hamming distance to the nearest affine function: 2^(n-1) - max|W|/2."""
    w = walsh_spectrum(tt)
    return (len(tt) - int(np.abs(w).max())) // 2


def bent_nonlinearity_bound(n: int) -> int:
    """Covering-radius bound 2^(n-1) - 2^(n/2-1), attained exactly by bent functions (n even)."""
    if n % 2:
        raise ValueError("bound is attained only for even n")
    return (1 << (n - 1)) - (1 << (n // 2 - 1))


def is_bent(tt: np.ndarray) -> bool:
    """f is bent iff n is even and |W_f(a)| = 2^(n/2) for every a."""
    n = num_vars(tt)
    if n % 2:
        return False
    w = walsh_spectrum(tt)
    return bool(np.all(np.abs(w) == (1 << (n // 2))))


def dual_bent(tt: np.ndarray) -> np.ndarray:
    """Dual of a bent function: (-1)^(f~(a)) = W_f(a) / 2^(n/2)."""
    if not is_bent(tt):
        raise ValueError("function is not bent")
    n = num_vars(tt)
    w = walsh_spectrum(tt) // (1 << (n // 2))
    return ((1 - w) // 2).astype(np.uint8)


def correlation_immunity(tt: np.ndarray) -> int:
    """Largest t with W_f(a)=0 for all 1 <= wt(a) <= t (Xiao-Massey)."""
    n = num_vars(tt)
    w = walsh_spectrum(tt)
    wt = popcount_table(n)
    t = 0
    for k in range(1, n + 1):
        if np.any(w[wt == k] != 0):
            break
        t = k
    return t


def resiliency(tt: np.ndarray) -> int:
    """Resiliency order: correlation immunity if balanced, else -1."""
    return correlation_immunity(tt) if is_balanced(tt) else -1


def absolute_indicator(tt: np.ndarray) -> int:
    """max_{a != 0} |r_f(a)|; small values mean good global avalanche."""
    r = autocorrelation(tt)
    return int(np.abs(r[1:]).max())


def satisfies_pc(tt: np.ndarray, k: int) -> bool:
    """Propagation criterion PC(k): r_f(a) = 0 for all 1 <= wt(a) <= k."""
    n = num_vars(tt)
    r = autocorrelation(tt)
    wt = popcount_table(n)
    return bool(np.all(r[(wt >= 1) & (wt <= k)] == 0))


def siegenthaler_bound_ok(tt: np.ndarray) -> bool:
    """Check deg(f) <= n - t - 1 for t-resilient f (t<n-1), deg <= n-1 if balanced."""
    n = num_vars(tt)
    t = resiliency(tt)
    if t < 0:
        return True
    return algebraic_degree(tt) <= max(n - t - 1, 1) if t < n - 1 else True


@dataclass(frozen=True)
class Profile:
    n: int
    weight: int
    degree: int
    nonlinearity: int
    balanced: bool
    resiliency: int
    algebraic_immunity: int
    absolute_indicator: int


def profile(tt: np.ndarray) -> Profile:
    """Collect the standard cryptographic profile of ``tt``."""
    from .algebraic import algebraic_immunity
    return Profile(
        n=num_vars(tt), weight=int(np.sum(tt)), degree=algebraic_degree(tt),
        nonlinearity=nonlinearity(tt), balanced=is_balanced(tt),
        resiliency=resiliency(tt), algebraic_immunity=algebraic_immunity(tt),
        absolute_indicator=absolute_indicator(tt),
    )

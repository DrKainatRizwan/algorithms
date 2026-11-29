"""Renyi differential privacy (RDP) accounting for the subsampled Gaussian mechanism.

For Poisson sampling rate ``q`` and noise multiplier ``sigma`` the RDP of order
``alpha`` (integer) of one step is

    eps(alpha) = 1/(alpha-1) * log sum_{k=0}^{alpha} C(alpha,k) (1-q)^{alpha-k} q^k exp((k^2-k)/(2 sigma^2))

(Mironov, Talwar, Zhang 2019).  RDP composes additively over steps and is
converted to (eps, delta)-DP with the tight conversion of Balle et al. (2020).
"""
from __future__ import annotations

import math
from typing import Sequence

DEFAULT_ORDERS: tuple[int, ...] = tuple(range(2, 65)) + (80, 96, 128, 192, 256, 384, 512)


def _logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def rdp_gaussian(alpha: float, sigma: float) -> float:
    """RDP of the plain Gaussian mechanism with sensitivity 1: alpha / (2 sigma^2)."""
    if sigma <= 0:
        return math.inf
    return alpha / (2.0 * sigma * sigma)


def rdp_subsampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    """RDP at integer order ``alpha`` of one Poisson-subsampled Gaussian step."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if alpha < 2 or int(alpha) != alpha:
        raise ValueError("alpha must be an integer >= 2")
    if q == 0.0:
        return 0.0
    if sigma <= 0:
        return math.inf
    if q == 1.0:
        return rdp_gaussian(alpha, sigma)
    alpha = int(alpha)
    lq, l1q = math.log(q), math.log1p(-q)
    terms = [
        _log_comb(alpha, k) + (alpha - k) * l1q + k * lq + (k * k - k) / (2.0 * sigma * sigma)
        for k in range(alpha + 1)
    ]
    return _logsumexp(terms) / (alpha - 1)


def rdp_to_eps(orders: Sequence[int], rdp: Sequence[float], delta: float) -> tuple[float, int]:
    """Convert an RDP curve to (eps, delta)-DP; returns ``(eps, best_order)``."""
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    best, best_a = math.inf, orders[0]
    for a, r in zip(orders, rdp):
        if a <= 1 or math.isinf(r):
            continue
        eps = r + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        eps = max(eps, 0.0)
        if eps < best:
            best, best_a = eps, a
    return best, best_a


def compute_eps(q: float, sigma: float, steps: int, delta: float,
                orders: Sequence[int] = DEFAULT_ORDERS) -> float:
    """(eps, delta) guarantee after ``steps`` of DP-SGD."""
    rdp = [steps * rdp_subsampled_gaussian(q, sigma, a) for a in orders]
    return rdp_to_eps(orders, rdp, delta)[0]


def noise_for_target_eps(target_eps: float, q: float, steps: int, delta: float,
                         lo: float = 0.3, hi: float = 200.0, tol: float = 1e-3) -> float:
    """Smallest noise multiplier (bisection) giving eps <= ``target_eps``."""
    if compute_eps(q, hi, steps, delta) > target_eps:
        raise ValueError("target epsilon unreachable within the noise range")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if compute_eps(q, mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def strong_composition_eps(q: float, sigma: float, steps: int, delta: float) -> float:
    """Baseline: per-step (eps0, delta0) from the Gaussian mechanism, amplified by
    subsampling and combined with Dwork-Rothblum-Vadhan strong composition.

    Much looser than RDP accounting; kept for comparison.
    """
    delta0 = delta / (2.0 * steps)
    eps_step = math.sqrt(2.0 * math.log(1.25 / delta0)) / sigma
    eps_amp = math.log1p(q * math.expm1(eps_step))  # amplification by subsampling
    d = delta / 2.0
    return (math.sqrt(2.0 * steps * math.log(1.0 / d)) * eps_amp
            + steps * eps_amp * math.expm1(eps_amp))

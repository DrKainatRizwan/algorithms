"""Polar code construction: reliability estimates and information-set selection.

Three estimators of the synthetic-channel quality are provided:

* exact erasure probabilities for the BEC,
* the Bhattacharyya-parameter bound for general symmetric channels,
* Gaussian approximation of density evolution (Trifonov) for BI-AWGN.

All arrays are in *natural* order, consistent with :mod:`polar_codes.transform`:
index ``i`` of the output is the sub-channel carrying ``u_i``.
"""
from __future__ import annotations

import numpy as np

from .transform import log2_int


def bec_erasure_probabilities(n: int, eps: float) -> np.ndarray:
    """Exact erasure probability of every synthetic channel of a BEC(eps)."""
    m = log2_int(n)
    z = np.array([eps], dtype=float)
    for _ in range(m):
        new = np.empty(2 * len(z))
        new[0::2] = 2 * z - z * z
        new[1::2] = z * z
        z = new
    return z


def bhattacharyya_parameters(n: int, z0: float) -> np.ndarray:
    """Upper bounds on the Bhattacharyya parameter of each sub-channel."""
    return bec_erasure_probabilities(n, z0)  # same recursion, valid as a bound


def awgn_bhattacharyya(sigma: float) -> float:
    """Bhattacharyya parameter ``exp(-1/(2 sigma^2))`` of the BI-AWGN channel."""
    return float(np.exp(-1.0 / (2.0 * sigma ** 2)))


def _phi(x: np.ndarray) -> np.ndarray:
    """Trifonov's approximation of ``phi(x) = 1 - E[tanh(u/2)]``, ``u ~ N(x, 2x)``."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = x < 10.0
    out[small] = np.exp(-0.4527 * x[small] ** 0.86 + 0.0218)
    xl = x[~small]
    out[~small] = np.sqrt(np.pi / xl) * np.exp(-xl / 4.0) * (1.0 - 10.0 / (7.0 * xl))
    return np.minimum(out, 1.0)


def _phi_inv(y: np.ndarray, iters: int = 80) -> np.ndarray:
    """Invert the decreasing function :func:`_phi` by bisection (vectorised)."""
    y = np.asarray(y, dtype=float)
    lo = np.zeros_like(y)
    hi = np.full_like(y, 1e5)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        too_high = _phi(np.maximum(mid, 1e-12)) < y  # phi(mid) below target -> mid too large
        hi = np.where(too_high, mid, hi)
        lo = np.where(too_high, lo, mid)
    return 0.5 * (lo + hi)


def gaussian_approximation(n: int, sigma: float) -> np.ndarray:
    """Mean LLR of every synthetic channel under Gaussian approximation.

    Larger means indicate more reliable channels.  Check nodes use
    ``phi(m-) = 1 - (1 - phi(m))^2`` and variable nodes simply double the mean.
    """
    m = log2_int(n)
    mean = np.array([2.0 / sigma ** 2])
    for _ in range(m):
        p = _phi(mean)
        minus = _phi_inv(1.0 - (1.0 - p) ** 2)
        new = np.empty(2 * len(mean))
        new[0::2] = minus
        new[1::2] = 2.0 * mean
        mean = new
    return mean


def select_info_set(badness: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask selecting the ``k`` best channels (smallest ``badness``)."""
    n = len(badness)
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= N")
    order = np.argsort(badness, kind="stable")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def design_bec(n: int, k: int, eps: float) -> np.ndarray:
    """Information mask for a BEC(eps) design."""
    return select_info_set(bec_erasure_probabilities(n, eps), k)


def design_awgn_ga(n: int, k: int, ebn0_db: float) -> np.ndarray:
    """Information mask from Gaussian approximation at a design Eb/N0 (dB)."""
    from .channels import ebn0_to_sigma

    sigma = ebn0_to_sigma(ebn0_db, k / n)
    return select_info_set(-gaussian_approximation(n, sigma), k)


def design_awgn_bhattacharyya(n: int, k: int, ebn0_db: float) -> np.ndarray:
    """Information mask from the Bhattacharyya bound at a design Eb/N0 (dB)."""
    from .channels import ebn0_to_sigma

    sigma = ebn0_to_sigma(ebn0_db, k / n)
    return select_info_set(bhattacharyya_parameters(n, awgn_bhattacharyya(sigma)), k)

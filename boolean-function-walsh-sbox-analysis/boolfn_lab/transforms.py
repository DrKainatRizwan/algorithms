"""Fast butterfly transforms on truth tables of Boolean functions.

A Boolean function on ``n`` variables is stored as a ``numpy`` array of length
``2**n`` with entries in {0, 1}; entry ``x`` is ``f(x)`` where bit ``i`` of the
integer ``x`` is the value of variable ``x_i``.
"""
from __future__ import annotations

import numpy as np

_POPCOUNT_CACHE: dict[int, np.ndarray] = {}


def num_vars(tt: np.ndarray) -> int:
    """Return n for a truth table of length 2**n (raises if not a power of two)."""
    size = len(tt)
    n = size.bit_length() - 1
    if size < 1 or (1 << n) != size:
        raise ValueError("truth table length must be a power of two")
    return n


def popcount_table(n: int) -> np.ndarray:
    """Hamming weights of all integers in [0, 2**n)."""
    if n not in _POPCOUNT_CACHE:
        w = np.zeros(1 << n, dtype=np.int64)
        for i in range(n):
            w += (np.arange(1 << n) >> i) & 1
        _POPCOUNT_CACHE[n] = w
    return _POPCOUNT_CACHE[n]


def parity_table(n: int) -> np.ndarray:
    """Parity (Hamming weight mod 2) of all integers in [0, 2**n)."""
    return popcount_table(n) & 1


def wht(values: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard transform (unnormalised) in O(n 2^n)."""
    a = np.array(values, dtype=np.int64)
    size = len(a)
    h = 1
    while h < size:
        a = a.reshape(-1, 2, h)
        lo, hi = a[:, 0, :].copy(), a[:, 1, :].copy()
        a[:, 0, :] = lo + hi
        a[:, 1, :] = lo - hi
        h *= 2
    return a.reshape(size)


def wht_naive(values: np.ndarray) -> np.ndarray:
    """Reference O(4^n) transform used for validation and benchmarking."""
    size = len(values)
    n = num_vars(values)
    par = parity_table(n)
    idx = np.arange(size)
    out = np.zeros(size, dtype=np.int64)
    for a in range(size):
        sign = 1 - 2 * par[idx & a]
        out[a] = int(np.dot(sign, values))
    return out


def walsh_spectrum(tt: np.ndarray) -> np.ndarray:
    """Walsh spectrum W_f(a) = sum_x (-1)^(f(x) + a.x)."""
    return wht(1 - 2 * np.asarray(tt, dtype=np.int64))


def inverse_wht(spec: np.ndarray) -> np.ndarray:
    """Invert an (unnormalised) WHT."""
    return wht(spec) // len(spec)


def anf(tt: np.ndarray) -> np.ndarray:
    """Algebraic normal form coefficients via the binary Moebius transform.

    Entry ``m`` is 1 iff the monomial prod_{i in bits(m)} x_i appears in f.
    """
    a = np.array(tt, dtype=np.uint8)
    size = len(a)
    h = 1
    while h < size:
        a = a.reshape(-1, 2, h)
        a[:, 1, :] ^= a[:, 0, :]
        h *= 2
    return a.reshape(size)


def from_anf(coeffs: np.ndarray) -> np.ndarray:
    """Truth table from ANF coefficients (the Moebius transform is an involution)."""
    return anf(coeffs)


def autocorrelation(tt: np.ndarray) -> np.ndarray:
    """Autocorrelation r_f(a) = sum_x (-1)^(f(x)+f(x+a)) using Wiener-Khinchin."""
    w = walsh_spectrum(tt)
    return wht(w * w) // len(w)

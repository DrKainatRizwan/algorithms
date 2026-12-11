"""Vectorial Boolean functions (S-boxes): LAT, DDT and derived measures."""
from __future__ import annotations

import numpy as np

from .algebraic import algebraic_immunity
from .gf import GF2n
from .properties import algebraic_degree
from .transforms import num_vars, parity_table, wht


def _check(sbox: np.ndarray) -> tuple[int, int]:
    n = num_vars(sbox)
    m = max(int(sbox.max()).bit_length(), 1)
    return n, m


def component(sbox: np.ndarray, b: int) -> np.ndarray:
    """Component function b . S(x) as a truth table."""
    n = num_vars(sbox)
    par = parity_table(max(int(sbox.max()).bit_length(), n))
    return par[np.asarray(sbox) & b].astype(np.uint8)


def lat(sbox: np.ndarray, m: int | None = None) -> np.ndarray:
    """Linear approximation table; ``L[a, b] = sum_x (-1)^(a.x + b.S(x))``."""
    sbox = np.asarray(sbox, dtype=np.int64)
    n = num_vars(sbox)
    m = m or max(n, int(sbox.max()).bit_length())
    table = np.zeros((1 << n, 1 << m), dtype=np.int64)
    for b in range(1 << m):
        table[:, b] = wht(1 - 2 * component(sbox, b).astype(np.int64))
    return table


def ddt(sbox: np.ndarray, m: int | None = None) -> np.ndarray:
    """Difference distribution table; ``D[a, b] = #{x : S(x)^S(x^a) = b}``."""
    sbox = np.asarray(sbox, dtype=np.int64)
    n = num_vars(sbox)
    m = m or max(n, int(sbox.max()).bit_length())
    idx = np.arange(1 << n)
    table = np.zeros((1 << n, 1 << m), dtype=np.int64)
    for a in range(1 << n):
        table[a] = np.bincount(sbox ^ sbox[idx ^ a], minlength=1 << m)
    return table


def differential_uniformity(sbox: np.ndarray) -> int:
    """max_{a != 0, b} DDT[a, b]; 2 means APN."""
    return int(ddt(sbox)[1:].max())


def sbox_nonlinearity(sbox: np.ndarray) -> int:
    """Minimum nonlinearity over all nonzero component functions."""
    t = lat(sbox)
    n = num_vars(np.asarray(sbox))
    return ((1 << n) - int(np.abs(t[:, 1:]).max())) // 2


def is_permutation(sbox: np.ndarray) -> bool:
    return len(set(int(v) for v in sbox)) == len(sbox)


def is_apn(sbox: np.ndarray) -> bool:
    return differential_uniformity(sbox) == 2


def sbox_degree(sbox: np.ndarray) -> int:
    """Maximum algebraic degree of the coordinate functions."""
    m = max(int(np.asarray(sbox).max()).bit_length(), 1)
    return max(algebraic_degree(((np.asarray(sbox) >> i) & 1).astype(np.uint8))
               for i in range(m))


def min_component_ai(sbox: np.ndarray) -> int:
    """Smallest algebraic immunity over all nonzero component functions."""
    n = num_vars(np.asarray(sbox))
    return min(algebraic_immunity(component(sbox, b)) for b in range(1, 1 << n))


def inverse_sbox(n: int) -> np.ndarray:
    """Power-map x -> x^(2^n - 2) over GF(2^n) (inversion, 0 -> 0)."""
    f = GF2n(n)
    return np.array([f.inv(x) for x in range(1 << n)], dtype=np.int64)


def aes_sbox() -> np.ndarray:
    """The AES S-box: field inversion in GF(2^8) followed by an affine map."""
    inv = inverse_sbox(8)
    out = np.zeros(256, dtype=np.int64)
    for x in range(256):
        b = int(inv[x])
        s = 0
        for i in range(8):
            bit = ((b >> i) ^ (b >> ((i + 4) % 8)) ^ (b >> ((i + 5) % 8))
                   ^ (b >> ((i + 6) % 8)) ^ (b >> ((i + 7) % 8)) ^ (0x63 >> i)) & 1
            s |= bit << i
        out[x] = s
    return out


def gold_sbox(n: int, k: int = 1) -> np.ndarray:
    """Gold power map x -> x^(2^k + 1) over GF(2^n); APN when gcd(k, n) = 1."""
    f = GF2n(n)
    return np.array([f.pow(x, (1 << k) + 1) for x in range(1 << n)], dtype=np.int64)

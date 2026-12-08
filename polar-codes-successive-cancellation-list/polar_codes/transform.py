"""The polar transform ``x = u F^{(x)n}`` with ``F = [[1, 0], [1, 1]]`` (natural order)."""
from __future__ import annotations

import numpy as np


def log2_int(n: int) -> int:
    """Return ``log2(n)`` and raise unless ``n`` is a power of two."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"{n} is not a power of two")
    return n.bit_length() - 1


def polar_transform(u: np.ndarray) -> np.ndarray:
    """Apply the Arikan transform over GF(2) in ``O(N log N)`` with butterflies.

    Works on the last axis, so a batch of shape ``(B, N)`` is accepted.
    The transform is an involution: ``polar_transform(polar_transform(u)) == u``.
    """
    x = np.array(u, dtype=np.uint8, copy=True)
    n = x.shape[-1]
    log2_int(n)
    lead = x.shape[:-1]
    h = 1
    while h < n:
        v = x.reshape(*lead, n // (2 * h), 2, h)
        v[..., 0, :] ^= v[..., 1, :]
        h *= 2
    return x


def generator_matrix(n: int) -> np.ndarray:
    """Dense ``n x n`` generator ``F^{(x)m}`` over GF(2) (Kronecker power)."""
    m = log2_int(n)
    f = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    g = np.array([[1]], dtype=np.uint8)
    for _ in range(m):
        g = np.kron(g, f)
    return g


def bit_reversal_permutation(n: int) -> np.ndarray:
    """Index permutation that bit-reverses ``range(n)``."""
    m = log2_int(n)
    idx = np.arange(n)
    rev = np.zeros(n, dtype=int)
    for b in range(m):
        rev |= ((idx >> b) & 1) << (m - 1 - b)
    return rev


def encode_frozen(info_bits: np.ndarray, info_mask: np.ndarray) -> np.ndarray:
    """Place ``info_bits`` at the True positions of ``info_mask`` (frozen = 0) and encode."""
    info_mask = np.asarray(info_mask, dtype=bool)
    if int(info_mask.sum()) != len(info_bits):
        raise ValueError("number of info bits does not match the mask")
    u = np.zeros(len(info_mask), dtype=np.uint8)
    u[info_mask] = info_bits
    return polar_transform(u)

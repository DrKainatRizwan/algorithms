"""64-bit hashing helpers shared by every filter in the package.

All filters work on 64-bit hash values.  Integer keys are mixed with a
splitmix64-style finaliser (fast, well distributed); ``str``/``bytes`` keys are
first condensed to 64 bits with BLAKE2b.  A ``seed`` selects an independent
hash function, which is what makes the filters robust against adversaries who
do not know the seed.
"""
from __future__ import annotations

import hashlib
from typing import Hashable

MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def mix64(z: int) -> int:
    """splitmix64 finaliser: a bijection on 64-bit integers with strong avalanche."""
    z = (z + _GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def key_to_int(key: Hashable) -> int:
    """Condense a key (int, str or bytes) to a 64-bit integer."""
    if isinstance(key, int):
        return key & MASK64
    if isinstance(key, str):
        key = key.encode("utf-8")
    if isinstance(key, (bytes, bytearray)):
        return int.from_bytes(hashlib.blake2b(bytes(key), digest_size=8).digest(), "little")
    raise TypeError(f"unsupported key type: {type(key).__name__}")


def hash64(key: Hashable, seed: int = 0) -> int:
    """Seeded 64-bit hash of ``key``."""
    return mix64(key_to_int(key) ^ mix64(seed & MASK64))


def rotl64(x: int, r: int) -> int:
    """Rotate a 64-bit word left by ``r`` bits."""
    r %= 64
    return ((x << r) | (x >> (64 - r))) & MASK64 if r else x


def fast_range(h32: int, n: int) -> int:
    """Map a 32-bit value uniformly onto ``[0, n)`` without a modulo (Lemire)."""
    return ((h32 & 0xFFFFFFFF) * n) >> 32


def next_pow2(n: int) -> int:
    """Smallest power of two that is >= ``n`` (and >= 1)."""
    return 1 << max(0, (max(n, 1) - 1).bit_length())

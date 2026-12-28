"""Cuckoo filter (Fan, Andersen, Kaminsky, Mitzenmacher 2014).

Partial-key cuckoo hashing: each key is reduced to an ``f``-bit fingerprint that
may live in one of two buckets, ``i1`` and ``i2 = i1 xor H(fp)``.  Because the
alternate index depends only on the fingerprint and the current index, an item
can be relocated without access to the original key, which also enables
deletion.
"""
from __future__ import annotations

import math
import random
from typing import Hashable

from .hashing import hash64, next_pow2


class CuckooFilter:
    """Dynamic approximate-membership filter supporting deletion.

    Parameters
    ----------
    capacity:
        Number of keys the filter is sized for (at ~95% load for ``bucket_size=4``).
    fp_bits:
        Fingerprint width ``f``; the false-positive rate is about ``2b / 2^f``.
    bucket_size:
        Slots per bucket ``b``.
    max_kicks:
        Eviction chain length before an insert is declared failed.
    seed:
        Seeds the hash function and the eviction RNG.
    """

    def __init__(self, capacity: int, fp_bits: int = 12, bucket_size: int = 4,
                 max_kicks: int = 500, seed: int = 0) -> None:
        if not 1 <= fp_bits <= 32:
            raise ValueError("fp_bits must be in [1, 32]")
        self.fp_bits = fp_bits
        self.b = bucket_size
        self.max_kicks = max_kicks
        self.seed = seed
        self.num_buckets = next_pow2(math.ceil(capacity / (0.95 * bucket_size)))
        self._mask = self.num_buckets - 1
        self._fp_mask = (1 << fp_bits) - 1
        self._buckets: list[list[int]] = [[] for _ in range(self.num_buckets)]
        self._rng = random.Random(seed)
        self._count = 0

    # -- hashing -----------------------------------------------------------
    def _locate(self, key: Hashable) -> tuple[int, int, int]:
        h = hash64(key, self.seed)
        fp = (h >> 32) & self._fp_mask or 1  # 0 is reserved as "empty"
        i1 = (h & 0xFFFFFFFF) & self._mask
        return fp, i1, self._alt(i1, fp)

    def _alt(self, index: int, fp: int) -> int:
        return (index ^ hash64(fp, self.seed + 1)) & self._mask

    # -- operations --------------------------------------------------------
    def insert(self, key: Hashable) -> bool:
        """Insert ``key``; returns ``False`` (leaving the filter unchanged) if full."""
        fp, i1, i2 = self._locate(key)
        for i in (i1, i2):
            if len(self._buckets[i]) < self.b:
                self._buckets[i].append(fp)
                self._count += 1
                return True
        i = self._rng.choice((i1, i2))
        trail: list[tuple[int, int, int]] = []
        for _ in range(self.max_kicks):
            j = self._rng.randrange(self.b)
            old = self._buckets[i][j]
            self._buckets[i][j] = fp
            trail.append((i, j, old))
            fp = old
            i = self._alt(i, fp)
            if len(self._buckets[i]) < self.b:
                self._buckets[i].append(fp)
                self._count += 1
                return True
        for i, j, old in reversed(trail):  # roll back the failed eviction chain
            self._buckets[i][j] = old
        return False

    def __contains__(self, key: Hashable) -> bool:
        fp, i1, i2 = self._locate(key)
        return fp in self._buckets[i1] or fp in self._buckets[i2]

    def delete(self, key: Hashable) -> bool:
        """Remove one copy of ``key``'s fingerprint.  Only valid for inserted keys."""
        fp, i1, i2 = self._locate(key)
        for i in (i1, i2):
            if fp in self._buckets[i]:
                self._buckets[i].remove(fp)
                self._count -= 1
                return True
        return False

    def __len__(self) -> int:
        return self._count

    def load_factor(self) -> float:
        """Fraction of slots occupied."""
        return self._count / (self.num_buckets * self.b)

    def size_in_bits(self) -> int:
        """Space of the fingerprint table."""
        return self.num_buckets * self.b * self.fp_bits

    def expected_fpr(self) -> float:
        """Upper-bound estimate ``1 - (1 - 2^-f)^(2 b alpha)``."""
        return 1.0 - (1.0 - 2.0 ** -self.fp_bits) ** (2 * self.b * self.load_factor())

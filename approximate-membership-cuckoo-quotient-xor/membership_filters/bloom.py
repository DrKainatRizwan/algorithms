"""Classic Bloom filter (Bloom, 1970) with Kirsch-Mitzenmacher double hashing."""
from __future__ import annotations

import math
from typing import Hashable, Iterable

from .hashing import hash64, mix64


class BloomFilter:
    """Bit-array Bloom filter: no false negatives, no deletions.

    Parameters
    ----------
    num_bits:
        Size ``m`` of the bit array.
    num_hashes:
        Number ``k`` of probes per key.
    seed:
        Selects the hash family.
    """

    def __init__(self, num_bits: int, num_hashes: int, seed: int = 0) -> None:
        if num_bits < 1 or num_hashes < 1:
            raise ValueError("num_bits and num_hashes must be positive")
        self.m = num_bits
        self.k = num_hashes
        self.seed = seed
        self._bits = bytearray((num_bits + 7) // 8)
        self._count = 0

    @classmethod
    def from_capacity(cls, n: int, fpp: float, seed: int = 0) -> "BloomFilter":
        """Size the filter for ``n`` keys at target false-positive probability ``fpp``."""
        if not 0 < fpp < 1:
            raise ValueError("fpp must lie in (0, 1)")
        m = max(8, math.ceil(-n * math.log(fpp) / (math.log(2) ** 2)))
        k = max(1, round(m / max(n, 1) * math.log(2)))
        return cls(m, k, seed)

    def _probes(self, key: Hashable) -> Iterable[int]:
        h = hash64(key, self.seed)
        h1, h2 = h & 0xFFFFFFFF, (mix64(h) | 1) & 0xFFFFFFFF
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, key: Hashable) -> None:
        """Insert ``key``."""
        for p in self._probes(key):
            self._bits[p >> 3] |= 1 << (p & 7)
        self._count += 1

    def __contains__(self, key: Hashable) -> bool:
        return all(self._bits[p >> 3] >> (p & 7) & 1 for p in self._probes(key))

    def __len__(self) -> int:
        return self._count

    def size_in_bits(self) -> int:
        """Space used by the bit array."""
        return self.m

    def expected_fpr(self) -> float:
        """Textbook estimate ``(1 - e^{-kn/m})^k`` for the current load."""
        return (1.0 - math.exp(-self.k * self._count / self.m)) ** self.k

"""Xor filter (Graf & Lemire, 2020): a static filter built by hypergraph peeling.

Every key maps to three slots, one in each third of a table of ``~1.23 n``
fingerprints.  Construction peels the resulting 3-uniform hypergraph; when the
graph is peelable (w.h.p. at 1.23 n) fingerprints are assigned in reverse peeling
order so that ``B[h0] ^ B[h1] ^ B[h2] == fingerprint(key)`` for every key.
Queries are three memory reads and two XORs.
"""
from __future__ import annotations

from typing import Hashable, Iterable

import numpy as np

from .hashing import fast_range, hash64, mix64, rotl64


class ConstructionError(RuntimeError):
    """Raised when peeling fails for every attempted seed."""


class XorFilter:
    """Immutable approximate-membership filter with ``~1.23 f`` bits per key.

    Parameters
    ----------
    keys:
        Keys to store (duplicates are removed).
    fp_bits:
        Fingerprint width ``f`` (<= 32); false-positive rate is ``2^-f``.
    seed:
        Starting seed; construction retries with derived seeds on peel failure.
    max_attempts:
        Number of seeds to try before giving up.
    """

    def __init__(self, keys: Iterable[Hashable], fp_bits: int = 8, seed: int = 0,
                 max_attempts: int = 64) -> None:
        if not 1 <= fp_bits <= 32:
            raise ValueError("fp_bits must be in [1, 32]")
        self.fp_bits = fp_bits
        self._fp_mask = (1 << fp_bits) - 1
        unique = list(dict.fromkeys(keys))
        self.n = len(unique)
        self.block = (int(1.23 * self.n) + 32) // 3
        self.size = 3 * self.block
        self.attempts = 0
        for attempt in range(max_attempts):
            self.attempts = attempt + 1
            self.seed = mix64(seed + attempt)
            table = self._try_build(unique)
            if table is not None:
                dtype = np.uint8 if fp_bits <= 8 else np.uint16 if fp_bits <= 16 else np.uint32
                self._table = np.array(table, dtype=dtype)
                return
        raise ConstructionError(f"peeling failed after {max_attempts} attempts")

    # -- hashing -----------------------------------------------------------
    def _slots(self, h: int) -> tuple[int, int, int]:
        b = self.block
        return (fast_range(h, b),
                b + fast_range(rotl64(h, 21) >> 0, b),
                2 * b + fast_range(rotl64(h, 42), b))

    def _fingerprint(self, h: int) -> int:
        return mix64(h ^ 0xA5A5A5A5DEADBEEF) & self._fp_mask

    # -- construction ------------------------------------------------------
    def _try_build(self, keys: list[Hashable]) -> list[int] | None:
        count = [0] * self.size
        xors = [0] * self.size
        for key in keys:
            h = hash64(key, self.seed)
            for s in self._slots(h):
                count[s] += 1
                xors[s] ^= h
        queue = [i for i, c in enumerate(count) if c == 1]
        stack: list[tuple[int, int]] = []
        while queue:
            i = queue.pop()
            if count[i] != 1:
                continue
            h = xors[i]
            stack.append((h, i))
            for s in self._slots(h):
                count[s] -= 1
                xors[s] ^= h
                if count[s] == 1:
                    queue.append(s)
        if len(stack) != len(keys):
            return None
        table = [0] * self.size
        for h, i in reversed(stack):
            s0, s1, s2 = self._slots(h)
            table[i] = self._fingerprint(h) ^ table[s0] ^ table[s1] ^ table[s2]
        return table

    # -- queries -----------------------------------------------------------
    def __contains__(self, key: Hashable) -> bool:
        h = hash64(key, self.seed)
        s0, s1, s2 = self._slots(h)
        t = self._table
        return self._fingerprint(h) == int(t[s0]) ^ int(t[s1]) ^ int(t[s2])

    def __len__(self) -> int:
        return self.n

    def size_in_bits(self) -> int:
        """Space of the fingerprint array."""
        return self.size * self.fp_bits

    def expected_fpr(self) -> float:
        """Exactly ``2^-f`` for absent keys."""
        return 2.0 ** -self.fp_bits

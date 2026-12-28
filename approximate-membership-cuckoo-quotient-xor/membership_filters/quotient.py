"""Quotient filter (Bender et al., 2012).

A key's 64-bit hash ``p`` is split into a *quotient* ``q`` (the ``q_bits`` high
bits of the retained fingerprint, used as a canonical slot) and a *remainder*
``r``.  Remainders sharing a quotient form a sorted *run*; runs are stored
contiguously, possibly shifted right of their canonical slot, and three
metadata bits per slot (occupied / continuation / shifted) allow decoding.
"""
from __future__ import annotations

from typing import Hashable, Iterator

from .hashing import hash64


class QuotientFilter:
    """Cache-friendly filter that supports deletion and enumeration.

    Parameters
    ----------
    q_bits:
        ``log2`` of the number of slots.
    r_bits:
        Remainder width; false-positive rate is roughly ``alpha * 2^-r``.
    seed:
        Hash seed.
    """

    def __init__(self, q_bits: int, r_bits: int = 8, seed: int = 0) -> None:
        if q_bits < 1 or r_bits < 1 or q_bits + r_bits > 64:
            raise ValueError("invalid q_bits / r_bits")
        self.q_bits, self.r_bits, self.seed = q_bits, r_bits, seed
        self.size = 1 << q_bits
        self._rem: list[int | None] = [None] * self.size
        self._occ = [False] * self.size
        self._cont = [False] * self.size
        self._shift = [False] * self.size
        self._count = 0

    @property
    def capacity(self) -> int:
        """Maximum number of fingerprints (one slot always stays free)."""
        return self.size - 1

    # -- helpers -----------------------------------------------------------
    def _split(self, key: Hashable) -> tuple[int, int]:
        fp = hash64(key, self.seed) >> (64 - self.q_bits - self.r_bits)
        return fp >> self.r_bits, fp & ((1 << self.r_bits) - 1)

    def _inc(self, i: int) -> int:
        return (i + 1) & (self.size - 1)

    def _dec(self, i: int) -> int:
        return (i - 1) & (self.size - 1)

    def _run_start(self, q: int) -> int:
        """Index where the run of quotient ``q`` starts (or would start)."""
        b = q
        while self._shift[b]:
            b = self._dec(b)
        s = b
        while b != q:
            s = self._inc(s)
            while self._cont[s]:
                s = self._inc(s)
            b = self._inc(b)
            while not self._occ[b]:
                b = self._inc(b)
        return s

    # -- operations --------------------------------------------------------
    def insert(self, key: Hashable) -> bool:
        """Insert ``key``; returns ``False`` if full.  Set semantics: duplicates are ignored."""
        q, r = self._split(key)
        return self._insert_qr(q, r)

    def _insert_qr(self, q: int, r: int) -> bool:
        if self._rem[q] is None and not self._occ[q] and self._count < self.capacity:
            self._rem[q] = r
            self._occ[q] = True
            self._count += 1
            return True
        was_occ = self._occ[q]
        if not was_occ and self._count >= self.capacity:
            return False
        if was_occ and self._contains_qr(q, r):
            return True
        if self._count >= self.capacity:
            return False
        self._occ[q] = True
        s = self._run_start(q)
        pos = s
        if was_occ:
            while True:
                cur = self._rem[pos]
                if cur is not None and cur >= r:
                    break
                pos = self._inc(pos)
                if not self._cont[pos]:
                    break
        # shift [pos, e) right by one where e is the first empty slot
        e = pos
        while self._rem[e] is not None:
            e = self._inc(e)
        j = e
        while j != pos:
            p = self._dec(j)
            self._rem[j], self._cont[j], self._shift[j] = self._rem[p], self._cont[p], True
            j = p
        self._rem[pos] = r
        self._cont[pos] = was_occ and pos != s
        self._shift[pos] = pos != q
        if was_occ and pos == s:
            self._cont[self._inc(s)] = True  # old run head becomes a continuation
        self._count += 1
        return True

    def _contains_qr(self, q: int, r: int) -> bool:
        if not self._occ[q]:
            return False
        pos = self._run_start(q)
        while True:
            cur = self._rem[pos]
            if cur == r:
                return True
            if cur is not None and cur > r:
                return False
            pos = self._inc(pos)
            if not self._cont[pos]:
                return False

    def __contains__(self, key: Hashable) -> bool:
        return self._contains_qr(*self._split(key))

    def _cluster_start(self, q: int) -> int:
        b = q
        while self._shift[b]:
            b = self._dec(b)
        return b

    def delete(self, key: Hashable) -> bool:
        """Delete one fingerprint matching ``key`` by re-encoding its cluster."""
        q, r = self._split(key)
        if not self._contains_qr(q, r):
            return False
        start = self._cluster_start(q)
        pairs, end = self._decode_cluster(start)
        pairs.remove((q, r))
        i = start
        while i != end:
            self._rem[i] = None
            self._occ[i] = self._cont[i] = self._shift[i] = False
            i = self._inc(i)
        self._count -= len(pairs) + 1
        for pq, pr in pairs:
            self._insert_qr(pq, pr)
        return True

    def _decode_cluster(self, start: int) -> tuple[list[tuple[int, int]], int]:
        pairs: list[tuple[int, int]] = []
        pending: list[int] = []
        cur_q = start
        i = start
        while self._rem[i] is not None and (i == start or self._shift[i]):
            if self._occ[i]:
                pending.append(i)
            if not self._cont[i]:
                cur_q = pending.pop(0)
            pairs.append((cur_q, self._rem[i]))  # type: ignore[arg-type]
            i = self._inc(i)
        return pairs, i

    def fingerprints(self) -> Iterator[tuple[int, int]]:
        """Yield all stored ``(quotient, remainder)`` pairs (cluster by cluster)."""
        for i in range(self.size):
            if self._rem[i] is not None and not self._shift[i]:
                yield from self._decode_cluster(i)[0]

    def merge(self, other: "QuotientFilter") -> "QuotientFilter":
        """Union of two filters with identical parameters, without the original keys."""
        if (self.q_bits, self.r_bits, self.seed) != (other.q_bits, other.r_bits, other.seed):
            raise ValueError("filters must share q_bits, r_bits and seed")
        out = QuotientFilter(self.q_bits, self.r_bits, self.seed)
        for f in (self, other):
            for q, r in f.fingerprints():
                if not out._insert_qr(q, r):
                    raise OverflowError("merged filter is full")
        return out

    def __len__(self) -> int:
        return self._count

    def load_factor(self) -> float:
        """Occupied fraction of slots."""
        return self._count / self.size

    def size_in_bits(self) -> int:
        """Remainder plus three metadata bits per slot."""
        return self.size * (self.r_bits + 3)

    def expected_fpr(self) -> float:
        """Approximation ``1 - exp(-alpha / 2^r)``."""
        import math
        return 1.0 - math.exp(-self.load_factor() / (1 << self.r_bits))

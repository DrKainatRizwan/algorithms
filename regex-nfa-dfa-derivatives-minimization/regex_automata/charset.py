"""Character sets as normalised interval lists, and alphabet partitioning.

A :class:`CharSet` is an immutable set of Unicode code points stored as sorted,
disjoint, non-adjacent closed intervals.  An :class:`Alphabet` partitions the
whole code-point space into the coarsest classes that no supplied set can
distinguish, so automata only need one transition per class rather than one
per character.
"""
from __future__ import annotations

from bisect import bisect_right
from typing import Iterable, Sequence

MAX_CODE = 0x10FFFF


def _normalise(ranges: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    items = sorted((lo, hi) for lo, hi in ranges if lo <= hi)
    out: list[list[int]] = []
    for lo, hi in items:
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return tuple((lo, hi) for lo, hi in out)


def _fmt(code: int) -> str:
    ch = chr(code)
    return ch if ch.isascii() and ch.isalnum() else f"\\u{code:04x}"


class CharSet:
    """Immutable set of code points."""

    __slots__ = ("ranges", "_hash")

    def __init__(self, ranges: Iterable[tuple[int, int]] = ()) -> None:
        self.ranges: tuple[tuple[int, int], ...] = _normalise(ranges)
        self._hash = hash(self.ranges)

    # constructors -----------------------------------------------------
    @classmethod
    def single(cls, ch: str) -> "CharSet":
        return cls([(ord(ch), ord(ch))])

    @classmethod
    def of(cls, chars: str) -> "CharSet":
        return cls([(ord(c), ord(c)) for c in chars])

    @classmethod
    def span(cls, lo: str, hi: str) -> "CharSet":
        return cls([(ord(lo), ord(hi))])

    @classmethod
    def any(cls) -> "CharSet":
        return cls([(0, MAX_CODE)])

    # algebra ------------------------------------------------------------
    def union(self, other: "CharSet") -> "CharSet":
        return CharSet(self.ranges + other.ranges)

    def complement(self) -> "CharSet":
        out: list[tuple[int, int]] = []
        prev = 0
        for lo, hi in self.ranges:
            if lo > prev:
                out.append((prev, lo - 1))
            prev = hi + 1
        if prev <= MAX_CODE:
            out.append((prev, MAX_CODE))
        return CharSet(out)

    def intersect(self, other: "CharSet") -> "CharSet":
        out: list[tuple[int, int]] = []
        i = j = 0
        a, b = self.ranges, other.ranges
        while i < len(a) and j < len(b):
            lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
            if lo <= hi:
                out.append((lo, hi))
            if a[i][1] < b[j][1]:
                i += 1
            else:
                j += 1
        return CharSet(out)

    def difference(self, other: "CharSet") -> "CharSet":
        return self.intersect(other.complement())

    # queries ------------------------------------------------------------
    def contains_code(self, code: int) -> bool:
        lo, hi = 0, len(self.ranges)
        while lo < hi:
            mid = (lo + hi) // 2
            a, b = self.ranges[mid]
            if code < a:
                hi = mid
            elif code > b:
                lo = mid + 1
            else:
                return True
        return False

    def __contains__(self, ch: str) -> bool:
        return self.contains_code(ord(ch))

    def is_empty(self) -> bool:
        return not self.ranges

    def size(self) -> int:
        return sum(hi - lo + 1 for lo, hi in self.ranges)

    def min_code(self) -> int:
        if not self.ranges:
            raise ValueError("empty character set")
        return self.ranges[0][0]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CharSet) and self.ranges == other.ranges

    def __hash__(self) -> int:
        return self._hash

    def __repr__(self) -> str:
        return self.render()

    def render(self) -> str:
        """Unambiguous rendering used in node keys and debugging output."""
        if len(self.ranges) == 1 and self.ranges[0][0] == self.ranges[0][1]:
            return _fmt(self.ranges[0][0])
        parts = []
        for lo, hi in self.ranges:
            parts.append(_fmt(lo) if lo == hi else f"{_fmt(lo)}-{_fmt(hi)}")
        return "[" + ",".join(parts) + "]"


class Alphabet:
    """Coarsest partition of code points induced by a family of sets."""

    def __init__(self, sets: Iterable[CharSet] = ()) -> None:
        sets = list(sets)
        points = {0, MAX_CODE + 1}
        for s in sets:
            for lo, hi in s.ranges:
                points.add(lo)
                points.add(hi + 1)
        pts = sorted(points)
        self._starts: list[int] = pts[:-1]
        signature_to_class: dict[tuple[int, ...], int] = {}
        self._atom_class: list[int] = []
        class_ranges: list[list[tuple[int, int]]] = []
        for lo, nxt in zip(pts, pts[1:]):
            sig = tuple(k for k, s in enumerate(sets) if s.contains_code(lo))
            cid = signature_to_class.setdefault(sig, len(signature_to_class))
            if cid == len(class_ranges):
                class_ranges.append([])
            class_ranges[cid].append((lo, nxt - 1))
            self._atom_class.append(cid)
        self.classes: list[CharSet] = [CharSet(r) for r in class_ranges]
        self.reps: list[int] = [c.min_code() for c in self.classes]

    def __len__(self) -> int:
        return len(self.classes)

    def classify_code(self, code: int) -> int:
        return self._atom_class[bisect_right(self._starts, code) - 1]

    def classify(self, ch: str) -> int:
        return self.classify_code(ord(ch))

    def class_size(self, cid: int) -> int:
        return self.classes[cid].size()

    def refine(self, other: "Alphabet") -> "Alphabet":
        """Common refinement of two alphabets."""
        return Alphabet(list(self.classes) + list(other.classes))

    @staticmethod
    def of_sets(sets: Sequence[CharSet]) -> "Alphabet":
        return Alphabet(sets)

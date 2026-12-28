"""Empirical and theoretical comparison utilities for approximate-membership filters."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable, Iterable, Protocol, Sequence


class MembershipFilter(Protocol):
    """Structural type shared by all filters in this package."""

    def __contains__(self, key: Hashable) -> bool: ...
    def size_in_bits(self) -> int: ...
    def __len__(self) -> int: ...


def measure_fpr(filt: MembershipFilter, negatives: Iterable[Hashable]) -> float:
    """Fraction of keys in ``negatives`` (assumed absent) reported as present."""
    total = hits = 0
    for key in negatives:
        total += 1
        hits += key in filt
    if total == 0:
        raise ValueError("no negative keys supplied")
    return hits / total


def false_negatives(filt: MembershipFilter, positives: Iterable[Hashable]) -> int:
    """Count of inserted keys the filter fails to report (must be zero)."""
    return sum(1 for key in positives if key not in filt)


def bits_per_key(filt: MembershipFilter) -> float:
    """Total filter bits divided by stored keys."""
    return filt.size_in_bits() / max(len(filt), 1)


def information_lower_bound(fpr: float) -> float:
    """Minimum bits per key ``log2(1/eps)`` for any approximate-membership structure."""
    return math.log2(1.0 / fpr)


def bloom_bits_per_key(fpr: float) -> float:
    """Bits per key an optimally tuned Bloom filter needs: ``1.44 log2(1/eps)``."""
    return information_lower_bound(fpr) / math.log(2)


def wilson_interval(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    p = hits / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class FilterReport:
    """One row of a comparison table."""

    name: str
    bits_per_key: float
    fpr: float
    false_negatives: int


def compare(filters: Sequence[tuple[str, MembershipFilter]], positives: Sequence[Hashable],
            negatives: Sequence[Hashable]) -> list[FilterReport]:
    """Measure space, false-positive rate and soundness of each named filter."""
    return [FilterReport(name, bits_per_key(f), measure_fpr(f, negatives),
                         false_negatives(f, positives)) for name, f in filters]

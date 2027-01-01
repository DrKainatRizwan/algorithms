"""Information-set decoding: Prange, Lee-Brickell and Stern.

All three solve the syndrome decoding problem: given ``H`` and ``s``, find
``e`` of weight ``t`` with ``H e = s``. Each iteration picks a random
information set, brings ``H`` to systematic form and hopes the unknown error
has a favourable distribution between the two parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb, log2

import numpy as np

from .linalg import rref


@dataclass(frozen=True)
class IsdResult:
    """Outcome of a successful search."""

    error: np.ndarray
    iterations: int


def _columns_as_ints(matrix: np.ndarray) -> list[int]:
    """Pack each column into an integer, bit ``i`` holding row ``i``."""
    packed = np.packbits(matrix, axis=0, bitorder="little")
    return [int.from_bytes(packed[:, j].tobytes(), "little") for j in range(matrix.shape[1])]


def _systematic(
    h: np.ndarray, s: np.ndarray, rng: np.random.Generator
) -> tuple[list[int], list[int], list[int], int]:
    """Random Gaussian elimination of ``[H | s]``.

    Returns ``(pivots, free, free_columns, syndrome)``.
    """
    n = h.shape[1]
    augmented = np.concatenate([h, s[:, None]], axis=1)
    reduced, pivots = rref(augmented, rng.permutation(n))
    # Shuffled so that Stern's two halves are not tied to code positions.
    free = rng.permutation(np.setdiff1d(np.arange(n), pivots))
    r = len(pivots)
    if reduced[r:, n].any():
        raise ValueError("syndrome is not in the column space of H")
    columns = _columns_as_ints(reduced[:r][:, np.append(free, n)])
    return pivots, free.tolist(), columns[:-1], columns[-1]


def _assemble(n: int, pivots: list[int], residual: int, chosen: list[int]) -> np.ndarray:
    error = np.zeros(n, dtype=np.uint8)
    for row, col in enumerate(pivots):
        error[col] = (residual >> row) & 1
    error[chosen] = 1
    return error


def lee_brickell(
    h: np.ndarray,
    s: np.ndarray,
    t: int,
    rng: np.random.Generator,
    p: int = 2,
    max_iterations: int = 10_000,
) -> IsdResult | None:
    """Allow exactly ``p`` error positions inside the information set."""
    if not 0 <= p <= t:
        raise ValueError("need 0 <= p <= t")
    for iteration in range(1, max_iterations + 1):
        pivots, free, columns, target = _systematic(h, s, rng)
        for subset in combinations(range(len(free)), p):
            residual = target
            for j in subset:
                residual ^= columns[j]
            if residual.bit_count() == t - p:
                chosen = [free[j] for j in subset]
                return IsdResult(_assemble(h.shape[1], pivots, residual, chosen), iteration)
    return None


def prange(
    h: np.ndarray,
    s: np.ndarray,
    t: int,
    rng: np.random.Generator,
    max_iterations: int = 100_000,
) -> IsdResult | None:
    """Prange's 1962 algorithm: no errors inside the information set."""
    return lee_brickell(h, s, t, rng, p=0, max_iterations=max_iterations)


def stern(
    h: np.ndarray,
    s: np.ndarray,
    t: int,
    rng: np.random.Generator,
    p: int = 2,
    window: int = 8,
    max_iterations: int = 10_000,
) -> IsdResult | None:
    """Stern's meet-in-the-middle search.

    The information set is split in two halves with ``p`` errors each, and
    ``window`` redundancy bits are required to be error free, which turns the
    search into a collision problem on those bits.
    """
    if not 0 <= 2 * p <= t:
        raise ValueError("need 2p <= t")
    mask = (1 << window) - 1
    for iteration in range(1, max_iterations + 1):
        pivots, free, columns, target = _systematic(h, s, rng)
        half = len(free) // 2
        table: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
        for subset in combinations(range(half), p):
            total = 0
            for j in subset:
                total ^= columns[j]
            table.setdefault(total & mask, []).append((total, subset))
        for subset in combinations(range(half, len(free)), p):
            total = target
            for j in subset:
                total ^= columns[j]
            for other, left in table.get(total & mask, ()):
                residual = total ^ other
                if residual.bit_count() == t - 2 * p:
                    chosen = [free[j] for j in left + subset]
                    return IsdResult(_assemble(h.shape[1], pivots, residual, chosen), iteration)
    return None


def success_probability(
    n: int, k: int, t: int, algorithm: str = "prange", p: int = 2, window: int = 8
) -> float:
    """``log2`` of the probability that one iteration succeeds."""
    total = comb(n, t)
    if algorithm == "prange":
        good = comb(n - k, t)
    elif algorithm == "lee-brickell":
        good = comb(k, p) * comb(n - k, t - p)
    elif algorithm == "stern":
        good = comb(k // 2, p) * comb(k - k // 2, p) * comb(n - k - window, t - 2 * p)
    else:
        raise ValueError(f"unknown algorithm {algorithm!r}")
    return log2(good) - log2(total) if good else float("-inf")


def work_factor(n: int, k: int, t: int, algorithm: str = "prange", p: int = 2) -> float:
    """Approximate ``log2`` of the bit operations needed to decode.

    Charges ``(n-k)^2 n / 2`` for elimination plus the enumeration cost. For
    Stern the window is optimised. Memory access costs are ignored, so these
    figures are optimistic for the attacker.
    """
    r = n - k
    gauss = r * r * n / 2
    if algorithm != "stern":
        enumeration = comb(k, p) * r if algorithm == "lee-brickell" else 0
        return log2(gauss + enumeration) - success_probability(n, k, t, algorithm, p)
    lists = comb(k // 2, p)
    best = float("inf")
    for window in range(1, min(r - (t - 2 * p), 100)):
        cost = gauss + 2 * lists * p * window + 2 * lists**2 / 2**window * r
        best = min(best, log2(cost) - success_probability(n, k, t, "stern", p, window))
    return best

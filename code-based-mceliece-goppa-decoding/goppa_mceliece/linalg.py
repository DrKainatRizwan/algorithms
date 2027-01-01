"""Dense linear algebra over GF(2) on ``uint8`` arrays."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix (or vector) product modulo two."""
    return ((a.astype(np.int64) @ b.astype(np.int64)) & 1).astype(np.uint8)


def rref(
    matrix: np.ndarray, column_order: Sequence[int] | None = None
) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form and pivot columns.

    ``column_order`` sets the order in which columns are tried as pivots, which
    is how information-set algorithms select a random set of coordinates.
    """
    a = np.array(matrix, dtype=np.uint8)
    rows, cols = a.shape
    pivots: list[int] = []
    for col in range(cols) if column_order is None else column_order:
        r = len(pivots)
        if r == rows:
            break
        candidates = np.flatnonzero(a[r:, col])
        if not candidates.size:
            continue
        p = r + candidates[0]
        if p != r:
            a[[r, p]] = a[[p, r]]
        clear = np.flatnonzero(a[:, col])
        clear = clear[clear != r]
        a[clear] ^= a[r]
        pivots.append(int(col))
    return a, pivots


def rank(matrix: np.ndarray) -> int:
    """Rank over GF(2)."""
    return len(rref(matrix)[1])


def nullspace(matrix: np.ndarray) -> np.ndarray:
    """Rows forming a basis of ``{x : matrix @ x = 0}``."""
    reduced, pivots = rref(matrix)
    n = matrix.shape[1]
    free = np.setdiff1d(np.arange(n), pivots)
    basis = np.zeros((len(free), n), dtype=np.uint8)
    basis[np.arange(len(free)), free] = 1
    if pivots:
        basis[:, pivots] = reduced[: len(pivots)][:, free].T
    return basis


def inverse(matrix: np.ndarray) -> np.ndarray:
    """Inverse of a square matrix; raises ``ValueError`` if singular."""
    n = matrix.shape[0]
    augmented = np.concatenate([matrix, np.eye(n, dtype=np.uint8)], axis=1)
    reduced, pivots = rref(augmented, range(n))
    if len(pivots) != n:
        raise ValueError("matrix is singular")
    return reduced[:, n:]


def random_invertible(
    n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """A uniformly random invertible matrix together with its inverse."""
    while True:
        candidate = rng.integers(0, 2, size=(n, n), dtype=np.uint8)
        try:
            return candidate, inverse(candidate)
        except ValueError:
            continue


def random_error(n: int, weight: int, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random binary vector of the given Hamming weight."""
    e = np.zeros(n, dtype=np.uint8)
    e[rng.choice(n, size=weight, replace=False)] = 1
    return e

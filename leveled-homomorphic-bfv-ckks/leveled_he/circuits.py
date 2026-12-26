"""Higher-level circuits shared by both schemes."""

from __future__ import annotations

import numpy as np

from .bfv import BFV, BFVCiphertext
from .ckks import CKKS, CKKSCiphertext


def power_of_two_steps(width: int) -> list[int]:
    """Rotation steps used by :func:`encrypted_slot_sum`."""
    if width < 1 or width & (width - 1):
        raise ValueError("width must be a power of two")
    return [1 << i for i in range(width.bit_length() - 1)]


def encrypted_slot_sum(scheme: BFV | CKKS,
                       ct: BFVCiphertext | CKKSCiphertext,
                       width: int) -> BFVCiphertext | CKKSCiphertext:
    """Rotate-and-add: slot ``j`` receives ``sum(x[j : j+width])`` cyclically.

    With ``width`` equal to the row length every slot holds the full row sum,
    using ``log2(width)`` rotations.
    """
    for step in power_of_two_steps(width):
        ct = scheme.add(ct, scheme.rotate(ct, step))
    return ct


def matvec_steps(dim: int) -> list[int]:
    """Rotation steps used by :func:`encrypted_matvec`."""
    return list(range(1, dim))


def encrypted_matvec(scheme: BFV | CKKS, matrix: np.ndarray,
                     ct: BFVCiphertext | CKKSCiphertext
                     ) -> BFVCiphertext | CKKSCiphertext:
    """Plaintext matrix times encrypted vector by the Halevi-Shoup diagonals.

    The encrypted vector of length ``d`` must be tiled across the whole row
    (``np.tile``) so that cyclic rotation by ``< d`` behaves modulo ``d``.
    CKKS results are rescaled once.
    """
    dim = matrix.shape[0]
    row = scheme.n // 2
    if matrix.shape != (dim, dim) or row % dim:
        raise ValueError("matrix must be square with size dividing N/2")
    index = np.arange(dim)
    total = None
    for k in range(dim):
        diagonal = matrix[index, (index + k) % dim]
        if not np.any(diagonal) and not (k == dim - 1 and total is None):
            continue
        tiled = np.tile(diagonal, row // dim)
        if isinstance(scheme, BFV):
            tiled = np.tile(tiled, 2)
        term = scheme.mul_plain(scheme.rotate(ct, k), tiled)
        total = term if total is None else scheme.add(total, term)
    return scheme.rescale(total) if isinstance(scheme, CKKS) else total


def encrypted_polyval(scheme: CKKS, coeffs: list[float],
                      ct: CKKSCiphertext) -> CKKSCiphertext:
    """Horner evaluation of ``sum coeffs[i] * x^i`` using ``degree`` levels."""
    degree = len(coeffs) - 1
    if degree < 1:
        raise ValueError("polynomial must have degree at least one")
    if ct.level <= degree:
        raise ValueError("not enough levels for this degree")
    acc = scheme.rescale(scheme.mul_plain(ct, coeffs[-1]))
    acc = scheme.add_plain(acc, coeffs[-2])
    for c in reversed(coeffs[:-2]):
        acc = scheme.add_plain(scheme.multiply(acc, ct), c)
    return acc

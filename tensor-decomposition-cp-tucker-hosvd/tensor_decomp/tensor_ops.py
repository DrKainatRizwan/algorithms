"""Core multilinear-algebra primitives: unfolding, mode products, Khatri-Rao."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    """Mode-``mode`` matricisation (C order over the remaining modes).

    Result has shape ``(I_mode, prod(other dims))``; remaining modes keep their
    original order with the last one varying fastest.
    """
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def fold(matrix: np.ndarray, mode: int, shape: Sequence[int]) -> np.ndarray:
    """Inverse of :func:`unfold` for a tensor of the given ``shape``."""
    shape = tuple(shape)
    full = (shape[mode],) + shape[:mode] + shape[mode + 1:]
    return np.moveaxis(matrix.reshape(full), 0, mode)


def mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """n-mode product ``tensor x_mode matrix`` with ``matrix`` of shape (J, I_mode)."""
    if matrix.shape[1] != tensor.shape[mode]:
        raise ValueError("matrix columns must match tensor mode size")
    out = np.tensordot(matrix, tensor, axes=(1, mode))  # new axis first
    return np.moveaxis(out, 0, mode)


def multi_mode_product(tensor: np.ndarray, matrices: Sequence[np.ndarray],
                       skip: int | None = None, transpose: bool = False) -> np.ndarray:
    """Apply one matrix per mode (optionally transposed), skipping mode ``skip``."""
    out = tensor
    for m, mat in enumerate(matrices):
        if m == skip:
            continue
        out = mode_product(out, mat.T if transpose else mat, m)
    return out


def khatri_rao(matrices: Sequence[np.ndarray]) -> np.ndarray:
    """Column-wise Kronecker product; the first matrix varies slowest."""
    if not matrices:
        raise ValueError("need at least one matrix")
    rank = matrices[0].shape[1]
    out = matrices[0]
    for mat in matrices[1:]:
        if mat.shape[1] != rank:
            raise ValueError("all matrices need the same number of columns")
        out = (out[:, None, :] * mat[None, :, :]).reshape(-1, rank)
    return out


def cp_to_tensor(weights: np.ndarray, factors: Sequence[np.ndarray]) -> np.ndarray:
    """Reconstruct sum_r w_r a_r^(1) o ... o a_r^(N)."""
    shape = tuple(f.shape[0] for f in factors)
    kr = khatri_rao(list(factors[1:])) if len(factors) > 1 else np.ones((1, len(weights)))
    mat = (factors[0] * weights) @ kr.T
    return fold(mat, 0, shape)


def tucker_to_tensor(core: np.ndarray, factors: Sequence[np.ndarray]) -> np.ndarray:
    """Reconstruct ``core x_1 U1 x_2 U2 ...``."""
    return multi_mode_product(core, factors)


def relative_error(tensor: np.ndarray, approx: np.ndarray) -> float:
    """||T - approx||_F / ||T||_F."""
    denom = np.linalg.norm(tensor)
    return float(np.linalg.norm(tensor - approx) / (denom if denom > 0 else 1.0))

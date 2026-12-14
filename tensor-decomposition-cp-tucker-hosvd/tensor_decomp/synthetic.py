"""Synthetic tensor generators with known ground-truth structure."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .tensor_ops import cp_to_tensor, tucker_to_tensor


def random_cp_tensor(shape: Sequence[int], rank: int, seed: int = 0):
    """Return (tensor, weights, factors) for a random rank-``rank`` CP tensor."""
    rng = np.random.default_rng(seed)
    factors = []
    for dim in shape:
        f = rng.standard_normal((dim, rank))
        factors.append(f / np.linalg.norm(f, axis=0))
    weights = rng.uniform(1.0, 3.0, rank)
    return cp_to_tensor(weights, factors), weights, factors


def random_tucker_tensor(shape: Sequence[int], ranks: Sequence[int], seed: int = 0):
    """Return (tensor, core, factors) with orthonormal factor matrices."""
    rng = np.random.default_rng(seed)
    factors = [np.linalg.qr(rng.standard_normal((d, r)))[0] for d, r in zip(shape, ranks)]
    core = rng.standard_normal(tuple(ranks))
    return tucker_to_tensor(core, factors), core, factors


def add_noise(tensor: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add white Gaussian noise at the requested signal-to-noise ratio (dB)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(tensor.shape)
    scale = np.linalg.norm(tensor) / (np.linalg.norm(noise) * 10 ** (snr_db / 20))
    return tensor + scale * noise


def orthogonal_symmetric_tensor(dim: int, rank: int, seed: int = 0):
    """Symmetric order-3 tensor sum_r l_r v_r^{(x)3} with orthonormal v_r."""
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.standard_normal((dim, dim)))[0][:, :rank]
    lam = np.sort(rng.uniform(1.0, 4.0, rank))[::-1]
    t = np.einsum("r,ir,jr,kr->ijk", lam, q, q, q)
    return t, lam, q


def low_rank_mask(shape: Sequence[int], observed_fraction: float, seed: int = 0) -> np.ndarray:
    """Boolean mask with the given fraction of observed entries."""
    rng = np.random.default_rng(seed)
    return rng.random(tuple(shape)) < observed_fraction

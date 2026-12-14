"""Tensor completion by EM-style CP imputation and rank diagnostics."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .cp import CPResult, cp_als
from .tensor_ops import cp_to_tensor, khatri_rao, unfold


def cp_complete(tensor: np.ndarray, mask: np.ndarray, rank: int, n_outer: int = 60,
                inner_iter: int = 5, seed: int = 0) -> CPResult:
    """Complete a partially observed tensor with a rank-``rank`` CP model.

    Alternates between filling missing entries with the current model and a
    few ALS sweeps on the filled tensor (expectation-maximisation for a
    Gaussian model).
    """
    filled = np.where(mask, tensor, tensor[mask].mean())
    res = cp_als(filled, rank, n_iter=inner_iter, seed=seed, init="svd")
    for _ in range(n_outer):
        model = res.to_tensor()
        filled = np.where(mask, tensor, model)
        res = cp_als(filled, rank, n_iter=inner_iter, seed=seed, init="svd")
    return res


def corcondia(tensor: np.ndarray, weights: np.ndarray, factors: Sequence[np.ndarray]) -> float:
    """Core consistency diagnostic (Bro & Kiers, 2003); ~100 means a valid CP model.

    Solves for the least-squares Tucker core given the CP factors and measures
    its deviation from the superdiagonal identity core.
    """
    rank = len(weights)
    mats = [f * (weights ** (1.0 / len(factors))) for f in factors]
    # core = T x_n pinv(A_n)
    core = tensor
    for m, a in enumerate(mats):
        core = np.moveaxis(np.tensordot(np.linalg.pinv(a), core, axes=(1, m)), 0, m)
    ideal = np.zeros((rank,) * tensor.ndim)
    for r in range(rank):
        ideal[(r,) * tensor.ndim] = 1.0
    return float(100.0 * (1.0 - np.sum((core - ideal) ** 2) / rank))


def rank_scan(tensor: np.ndarray, max_rank: int, n_restarts: int = 3,
              seed: int = 0) -> Dict[int, Dict[str, float]]:
    """Relative error and CORCONDIA for ranks 1..max_rank."""
    out: Dict[int, Dict[str, float]] = {}
    for r in range(1, max_rank + 1):
        best = None
        for k in range(n_restarts):
            res = cp_als(tensor, r, seed=seed + k, n_iter=300)
            if best is None or res.errors[-1] < best.errors[-1]:
                best = res
        out[r] = {"error": best.errors[-1],
                  "corcondia": corcondia(tensor, best.weights, best.factors)}
    return out

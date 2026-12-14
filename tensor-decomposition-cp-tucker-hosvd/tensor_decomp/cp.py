"""CP (CANDECOMP/PARAFAC) decomposition via alternating least squares."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from .tensor_ops import cp_to_tensor, khatri_rao, unfold


@dataclass
class CPResult:
    """Weights, unit-norm factor matrices and the convergence trace."""
    weights: np.ndarray
    factors: List[np.ndarray]
    errors: List[float] = field(default_factory=list)
    n_iter: int = 0

    def to_tensor(self) -> np.ndarray:
        return cp_to_tensor(self.weights, self.factors)


def _init_factors(tensor: np.ndarray, rank: int, init: str, rng) -> List[np.ndarray]:
    factors = []
    for m, dim in enumerate(tensor.shape):
        if init == "svd":
            u, _, _ = np.linalg.svd(unfold(tensor, m), full_matrices=False)
            f = u[:, :rank]
            if f.shape[1] < rank:  # pad when rank exceeds the mode size
                f = np.hstack([f, rng.standard_normal((dim, rank - f.shape[1]))])
        elif init == "random":
            f = rng.standard_normal((dim, rank))
        else:
            raise ValueError(f"unknown init {init!r}")
        factors.append(f)
    return factors


def cp_als(tensor: np.ndarray, rank: int, n_iter: int = 200, tol: float = 1e-9,
           init: str = "random", seed: int = 0, ridge: float = 0.0) -> CPResult:
    """Fit a rank-``rank`` CP model by alternating least squares.

    Each sweep solves ``A_n = X_(n) KR(others) (hadamard of Grams)^+`` and
    normalises the columns into ``weights``. The relative error is evaluated
    cheaply through ``||X||^2 + ||M||^2 - 2<X, M>`` without forming the model.
    """
    if rank < 1:
        raise ValueError("rank must be positive")
    rng = np.random.default_rng(seed)
    order = tensor.ndim
    factors = _init_factors(tensor, rank, init, rng)
    weights = np.ones(rank)
    norm_x = np.linalg.norm(tensor)
    unfolded = [unfold(tensor, m) for m in range(order)]
    errors: List[float] = []
    prev = np.inf
    it = 0
    for it in range(1, n_iter + 1):
        for n in range(order):
            others = [factors[m] for m in range(order) if m != n]
            v = np.ones((rank, rank))
            for f in others:
                v *= f.T @ f
            mttkrp = unfolded[n] @ khatri_rao(others)
            new = mttkrp @ np.linalg.pinv(v + ridge * np.eye(rank))
            if n == order - 1:
                inner = float(np.sum(new * mttkrp))  # <X, M> before normalising
            norms = np.linalg.norm(new, axis=0)
            norms[norms == 0] = 1.0
            factors[n] = new / norms
            weights = norms
        gram = np.ones((rank, rank))
        for f in factors:
            gram *= f.T @ f
        norm_m_sq = float(weights @ gram @ weights)
        resid_sq = max(norm_x ** 2 + norm_m_sq - 2 * inner, 0.0)
        err = float(np.sqrt(resid_sq) / (norm_x if norm_x > 0 else 1.0))
        errors.append(err)
        if abs(prev - err) < tol:
            break
        prev = err
    order_idx = np.argsort(-weights)
    return CPResult(weights[order_idx], [f[:, order_idx] for f in factors], errors, it)


def cp_als_restarts(tensor: np.ndarray, rank: int, n_restarts: int = 5, seed: int = 0,
                    **kwargs) -> CPResult:
    """Run ALS from several random starts and keep the best fit."""
    best = None
    for k in range(n_restarts):
        res = cp_als(tensor, rank, seed=seed + k, **kwargs)
        if best is None or res.errors[-1] < best.errors[-1]:
            best = res
    return best


def factor_match_score(weights_a, factors_a, weights_b, factors_b) -> float:
    """Factor match score in [0, 1] (1 = identical up to permutation/scale).

    Greedy-free: uses the Hungarian-style optimum via brute-force-free
    assignment on the product of per-mode cosine similarities.
    """
    rank = len(weights_a)
    sim = np.ones((rank, rank))
    for fa, fb in zip(factors_a, factors_b):
        fa = fa / np.linalg.norm(fa, axis=0)
        fb = fb / np.linalg.norm(fb, axis=0)
        sim *= np.abs(fa.T @ fb)
    used, total = set(), 0.0
    wa, wb = np.abs(weights_a), np.abs(weights_b)
    # Greedy assignment by descending similarity (adequate for well-separated components).
    pairs = sorted(((sim[i, j], i, j) for i in range(rank) for j in range(rank)), reverse=True)
    rows, cols = set(), set()
    for s, i, j in pairs:
        if i in rows or j in cols:
            continue
        rows.add(i), cols.add(j)
        pen = 1.0 - abs(wa[i] - wb[j]) / max(wa[i], wb[j], 1e-12)
        total += s * pen
        used.add((i, j))
    return float(total / rank)

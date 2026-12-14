"""Tucker decomposition: truncated HOSVD, sequentially truncated HOSVD, HOOI."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

from .tensor_ops import multi_mode_product, mode_product, tucker_to_tensor, unfold


@dataclass
class TuckerResult:
    """Core tensor, orthonormal factors and the HOOI error trace."""
    core: np.ndarray
    factors: List[np.ndarray]
    errors: List[float] = field(default_factory=list)
    singular_values: List[np.ndarray] = field(default_factory=list)

    def to_tensor(self) -> np.ndarray:
        return tucker_to_tensor(self.core, self.factors)


def _check_ranks(tensor: np.ndarray, ranks: Sequence[int]) -> None:
    if len(ranks) != tensor.ndim:
        raise ValueError("need one rank per mode")
    for r, d in zip(ranks, tensor.shape):
        if not 1 <= r <= d:
            raise ValueError("each rank must lie in [1, mode size]")


def hosvd(tensor: np.ndarray, ranks: Sequence[int]) -> TuckerResult:
    """Truncated higher-order SVD (De Lathauwer et al., 2000).

    Error bound: ``||T - T_hat||^2 <= sum_n sum_{i>r_n} sigma_i^(n)^2``.
    """
    _check_ranks(tensor, ranks)
    factors, svals = [], []
    for m, r in enumerate(ranks):
        u, s, _ = np.linalg.svd(unfold(tensor, m), full_matrices=False)
        factors.append(u[:, :r])
        svals.append(s)
    core = multi_mode_product(tensor, factors, transpose=True)
    return TuckerResult(core, factors, [], svals)


def st_hosvd(tensor: np.ndarray, ranks: Sequence[int],
             order: Sequence[int] | None = None) -> TuckerResult:
    """Sequentially truncated HOSVD: shrink the tensor after each mode."""
    _check_ranks(tensor, ranks)
    order = list(order) if order is not None else list(range(tensor.ndim))
    factors: List[np.ndarray | None] = [None] * tensor.ndim
    svals: List[np.ndarray | None] = [None] * tensor.ndim
    core = tensor
    for m in order:
        u, s, _ = np.linalg.svd(unfold(core, m), full_matrices=False)
        factors[m] = u[:, :ranks[m]]
        svals[m] = s
        core = mode_product(core, factors[m].T, m)
    return TuckerResult(core, factors, [], svals)  # type: ignore[arg-type]


def hooi(tensor: np.ndarray, ranks: Sequence[int], n_iter: int = 50, tol: float = 1e-10,
         init: str = "hosvd", seed: int = 0) -> TuckerResult:
    """Higher-order orthogonal iteration (alternating subspace optimisation)."""
    _check_ranks(tensor, ranks)
    rng = np.random.default_rng(seed)
    if init == "hosvd":
        factors = hosvd(tensor, ranks).factors
    elif init == "random":
        factors = [np.linalg.qr(rng.standard_normal((d, r)))[0]
                   for d, r in zip(tensor.shape, ranks)]
    else:
        raise ValueError(f"unknown init {init!r}")
    norm_x = np.linalg.norm(tensor)
    errors: List[float] = []
    prev = np.inf
    core = multi_mode_product(tensor, factors, transpose=True)
    for _ in range(n_iter):
        for m in range(tensor.ndim):
            y = multi_mode_product(tensor, factors, skip=m, transpose=True)
            u, _, _ = np.linalg.svd(unfold(y, m), full_matrices=False)
            factors[m] = u[:, :ranks[m]]
        core = multi_mode_product(tensor, factors, transpose=True)
        # Orthonormal factors: ||T - T_hat||^2 = ||T||^2 - ||core||^2
        err = float(np.sqrt(max(norm_x ** 2 - np.linalg.norm(core) ** 2, 0.0)) / norm_x)
        errors.append(err)
        if abs(prev - err) < tol:
            break
        prev = err
    return TuckerResult(core, factors, errors, [])


def hosvd_error_bound(singular_values: Sequence[np.ndarray], ranks: Sequence[int]) -> float:
    """Upper bound on the absolute Frobenius error of truncated HOSVD."""
    return float(np.sqrt(sum(np.sum(s[r:] ** 2) for s, r in zip(singular_values, ranks))))


def compression_ratio(shape: Sequence[int], ranks: Sequence[int]) -> float:
    """Dense storage divided by Tucker storage (core + factors)."""
    dense = int(np.prod(shape))
    stored = int(np.prod(ranks)) + sum(d * r for d, r in zip(shape, ranks))
    return dense / stored

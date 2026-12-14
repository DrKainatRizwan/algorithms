"""Tensor power method with deflation for orthogonally decomposable tensors."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def tensor_apply(t: np.ndarray, v: np.ndarray) -> np.ndarray:
    """T(I, v, v) for a symmetric order-3 tensor."""
    return np.einsum("ijk,j,k->i", t, v, v)


def tensor_form(t: np.ndarray, v: np.ndarray) -> float:
    """T(v, v, v)."""
    return float(np.einsum("ijk,i,j,k->", t, v, v, v))


def power_iteration(t: np.ndarray, v0: np.ndarray, n_iter: int = 100,
                    tol: float = 1e-12) -> Tuple[float, np.ndarray]:
    """Iterate v <- T(I,v,v)/||T(I,v,v)|| and return (eigenvalue, eigenvector)."""
    v = v0 / np.linalg.norm(v0)
    for _ in range(n_iter):
        w = tensor_apply(t, v)
        nrm = np.linalg.norm(w)
        if nrm == 0:
            break
        w = w / nrm
        done = np.linalg.norm(w - v) < tol
        v = w
        if done:
            break
    return tensor_form(t, v), v


def tensor_power_method(t: np.ndarray, n_components: int, n_restarts: int = 10,
                        n_iter: int = 100, seed: int = 0
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Recover (lambda_r, v_r) of T = sum lambda_r v_r^{(x)3} (Anandkumar et al., 2014).

    Each component uses the best of several random restarts (largest eigenvalue)
    and is then deflated: ``T <- T - lambda v^{(x)3}``.
    """
    if t.ndim != 3 or len(set(t.shape)) != 1:
        raise ValueError("expected a cubic order-3 tensor")
    rng = np.random.default_rng(seed)
    dim = t.shape[0]
    work = t.copy()
    lams: List[float] = []
    vecs: List[np.ndarray] = []
    for _ in range(n_components):
        best_lam, best_v = -np.inf, None
        for _ in range(n_restarts):
            lam, v = power_iteration(work, rng.standard_normal(dim), n_iter)
            if lam > best_lam:
                best_lam, best_v = lam, v
        # Refine the winner a little further, as in the original algorithm.
        best_lam, best_v = power_iteration(work, best_v, n_iter)
        lams.append(best_lam)
        vecs.append(best_v)
        work = work - best_lam * np.einsum("i,j,k->ijk", best_v, best_v, best_v)
    return np.array(lams), np.array(vecs).T

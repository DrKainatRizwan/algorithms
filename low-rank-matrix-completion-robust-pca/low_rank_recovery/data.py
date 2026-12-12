"""Synthetic data generation and error metrics."""
from __future__ import annotations
import numpy as np


def low_rank_matrix(m: int, n: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    """Return an m x n matrix of exact rank `rank` (product of Gaussian factors)."""
    if rank < 1 or rank > min(m, n):
        raise ValueError("rank must be in [1, min(m, n)]")
    return rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n)) / np.sqrt(rank)


def random_mask(shape: tuple[int, int], frac_observed: float,
                rng: np.random.Generator) -> np.ndarray:
    """Boolean mask with approximately `frac_observed` True entries (uniform sampling)."""
    if not 0 < frac_observed <= 1:
        raise ValueError("frac_observed must be in (0, 1]")
    return rng.random(shape) < frac_observed


def sparse_corruption(shape: tuple[int, int], frac: float, magnitude: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Sparse matrix with random +/- `magnitude` entries on a `frac` fraction of positions."""
    support = rng.random(shape) < frac
    signs = rng.choice([-1.0, 1.0], size=shape)
    return support * signs * magnitude


def rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Root mean squared error, optionally restricted to a boolean mask."""
    d = a - b
    if mask is not None:
        d = d[mask]
    return float(np.sqrt(np.mean(d ** 2))) if d.size else 0.0


def relative_error(est: np.ndarray, truth: np.ndarray) -> float:
    """Frobenius relative error ||est - truth||_F / ||truth||_F."""
    return float(np.linalg.norm(est - truth) / max(np.linalg.norm(truth), 1e-300))


def incoherence(M: np.ndarray, rank: int) -> float:
    """Incoherence parameter mu of the rank-r column/row space (1 = most incoherent)."""
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    m, n = M.shape
    mu_u = m / rank * np.max(np.sum(U[:, :rank] ** 2, axis=1))
    mu_v = n / rank * np.max(np.sum(Vt[:rank].T ** 2, axis=1))
    return float(max(mu_u, mu_v))


def synthetic_ratings(n_users: int, n_items: int, rank: int, frac_observed: float,
                      noise: float, rng: np.random.Generator):
    """Ratings in [1, 5] from a latent-factor model; returns (full, observed, mask)."""
    latent = low_rank_matrix(n_users, n_items, rank, rng)
    latent = (latent - latent.mean()) / latent.std()
    full = np.clip(3.0 + 1.0 * latent, 1.0, 5.0)
    mask = random_mask(full.shape, frac_observed, rng)
    observed = np.clip(full + noise * rng.standard_normal(full.shape), 1.0, 5.0)
    return full, np.where(mask, observed, 0.0), mask

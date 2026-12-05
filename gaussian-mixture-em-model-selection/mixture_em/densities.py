"""Numerically stable Gaussian log-densities for several covariance structures."""

from __future__ import annotations

import numpy as np

COVARIANCE_TYPES = ("full", "diag", "spherical", "tied")
_LOG_2PI = float(np.log(2.0 * np.pi))


def logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    """Stable log(sum(exp(a))) along ``axis`` (removes that axis)."""
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    return np.squeeze(out, axis=axis)


def expand_covariances(covs: np.ndarray, cov_type: str, n_components: int, d: int) -> np.ndarray:
    """Return covariances as a ``(K, d, d)`` array regardless of storage type."""
    if cov_type == "full":
        return covs
    if cov_type == "tied":
        return np.broadcast_to(covs, (n_components, d, d)).copy()
    if cov_type == "diag":
        out = np.zeros((n_components, d, d))
        idx = np.arange(d)
        out[:, idx, idx] = covs
        return out
    if cov_type == "spherical":
        out = np.zeros((n_components, d, d))
        idx = np.arange(d)
        out[:, idx, idx] = covs[:, None]
        return out
    raise ValueError(f"unknown covariance type {cov_type!r}")


def gaussian_log_pdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Log density of N(mean, cov) at each row of ``X`` using a Cholesky factor."""
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)  # (d, n)
    maha = np.sum(z * z, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (d * _LOG_2PI + log_det + maha)


def component_log_prob(
    X: np.ndarray, means: np.ndarray, covs: np.ndarray, cov_type: str
) -> np.ndarray:
    """Return the ``(n, K)`` matrix of log N(x_i | mu_k, Sigma_k)."""
    n, d = X.shape
    K = means.shape[0]
    full = expand_covariances(covs, cov_type, K, d)
    out = np.empty((n, K))
    for k in range(K):
        out[:, k] = gaussian_log_pdf(X, means[k], full[k])
    return out

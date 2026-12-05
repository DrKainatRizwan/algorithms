"""Information criteria and model-order selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gmm import GaussianMixture


def n_parameters(n_components: int, d: int, covariance_type: str) -> int:
    """Number of free parameters of a GMM."""
    K = n_components
    cov = {
        "full": K * d * (d + 1) // 2,
        "diag": K * d,
        "spherical": K,
        "tied": d * (d + 1) // 2,
    }[covariance_type]
    return cov + K * d + (K - 1)


def aic(model: GaussianMixture, X: np.ndarray) -> float:
    """Akaike information criterion (lower is better)."""
    p = n_parameters(model.n_components, X.shape[1], model.covariance_type)
    return -2.0 * model.score(X) * X.shape[0] + 2.0 * p


def bic(model: GaussianMixture, X: np.ndarray) -> float:
    """Bayesian information criterion (lower is better)."""
    p = n_parameters(model.n_components, X.shape[1], model.covariance_type)
    n = X.shape[0]
    return -2.0 * model.score(X) * n + p * np.log(n)


def icl(model: GaussianMixture, X: np.ndarray) -> float:
    """Integrated completed likelihood: BIC plus the assignment entropy penalty."""
    r = model.predict_proba(X)
    entropy = -np.sum(r * np.log(np.maximum(r, 1e-300)))
    return bic(model, X) + 2.0 * entropy


@dataclass
class SelectionResult:
    """Outcome of a grid search over ``(K, covariance_type)``."""

    best_k: int
    best_type: str
    best_model: GaussianMixture
    scores: dict[tuple[int, str], float]
    criterion: str


def select_components(
    X: np.ndarray,
    k_range: range,
    covariance_types: tuple[str, ...] = ("full", "diag", "spherical", "tied"),
    criterion: str = "bic",
    n_init: int = 3,
    seed: int = 0,
) -> SelectionResult:
    """Fit every ``(K, covariance)`` pair and return the minimiser of the criterion."""
    fn = {"bic": bic, "aic": aic, "icl": icl}[criterion]
    scores: dict[tuple[int, str], float] = {}
    best: tuple[float, int, str, GaussianMixture] | None = None
    for ct in covariance_types:
        for k in k_range:
            m = GaussianMixture(k, covariance_type=ct, n_init=n_init, seed=seed).fit(X)
            s = float(fn(m, X))
            scores[(k, ct)] = s
            if best is None or s < best[0]:
                best = (s, k, ct, m)
    assert best is not None
    return SelectionResult(best[1], best[2], best[3], scores, criterion)

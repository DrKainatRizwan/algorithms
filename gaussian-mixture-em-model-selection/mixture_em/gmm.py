"""Gaussian mixture model fitted with the EM algorithm."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .densities import COVARIANCE_TYPES, component_log_prob, expand_covariances, logsumexp
from .initialization import kmeans, random_responsibilities


@dataclass
class GaussianMixture:
    """Mixture of Gaussians with full, diagonal, spherical or tied covariances.

    Parameters
    ----------
    n_components: number of mixture components ``K``.
    covariance_type: one of ``full``, ``diag``, ``spherical``, ``tied``.
    reg_covar: ridge added to covariance diagonals; prevents singular collapse.
    tol: stop when the mean log-likelihood improves by less than ``tol``.
    max_iter: maximum EM iterations per restart.
    n_init: independent restarts; the best log-likelihood is kept.
    init: ``kmeans`` (k-means++ then Lloyd) or ``random`` soft assignments.
    seed: seed for the internal generator, so fits are reproducible.
    """

    n_components: int = 2
    covariance_type: str = "full"
    reg_covar: float = 1e-6
    tol: float = 1e-6
    max_iter: int = 300
    n_init: int = 1
    init: str = "kmeans"
    seed: int = 0

    weights_: np.ndarray = field(init=False, default=None, repr=False)
    means_: np.ndarray = field(init=False, default=None, repr=False)
    covariances_: np.ndarray = field(init=False, default=None, repr=False)
    converged_: bool = field(init=False, default=False)
    n_iter_: int = field(init=False, default=0)
    lower_bound_: float = field(init=False, default=-np.inf)
    history_: list = field(init=False, default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if self.covariance_type not in COVARIANCE_TYPES:
            raise ValueError(f"covariance_type must be one of {COVARIANCE_TYPES}")
        if self.n_components < 1:
            raise ValueError("n_components must be >= 1")
        if self.init not in ("kmeans", "random"):
            raise ValueError("init must be 'kmeans' or 'random'")

    # ------------------------------------------------------------------ M-step
    def _m_step(self, X: np.ndarray, resp: np.ndarray) -> None:
        n, d = X.shape
        nk = resp.sum(0) + 10 * np.finfo(float).eps
        self.weights_ = nk / n
        self.means_ = (resp.T @ X) / nk[:, None]
        K = self.n_components
        ct = self.covariance_type
        reg = self.reg_covar
        if ct == "full":
            covs = np.empty((K, d, d))
            for k in range(K):
                diff = X - self.means_[k]
                covs[k] = (resp[:, k, None] * diff).T @ diff / nk[k]
                covs[k].flat[:: d + 1] += reg
        elif ct == "tied":
            covs = np.zeros((d, d))
            for k in range(K):
                diff = X - self.means_[k]
                covs += (resp[:, k, None] * diff).T @ diff
            covs /= nk.sum()
            covs.flat[:: d + 1] += reg
        elif ct == "diag":
            avg_x2 = resp.T @ (X * X) / nk[:, None]
            covs = avg_x2 - self.means_**2 + reg
        else:  # spherical
            avg_x2 = resp.T @ (X * X) / nk[:, None]
            covs = (avg_x2 - self.means_**2).mean(1) + reg
        self.covariances_ = np.maximum(covs, reg * 0.5) if ct in ("diag", "spherical") else covs

    # ------------------------------------------------------------------ E-step
    def _weighted_log_prob(self, X: np.ndarray) -> np.ndarray:
        lp = component_log_prob(X, self.means_, self.covariances_, self.covariance_type)
        return lp + np.log(self.weights_)[None, :]

    def _e_step(self, X: np.ndarray) -> tuple[float, np.ndarray]:
        wlp = self._weighted_log_prob(X)
        lse = logsumexp(wlp, axis=1)
        resp = np.exp(wlp - lse[:, None])
        return float(lse.mean()), resp

    # --------------------------------------------------------------------- fit
    def _initial_resp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, K = X.shape[0], self.n_components
        if self.init == "random":
            return random_responsibilities(n, K, rng)
        _, labels, _ = kmeans(X, K, rng)
        resp = np.zeros((n, K))
        resp[np.arange(n), labels] = 1.0
        return resp

    def fit(self, X: np.ndarray) -> "GaussianMixture":
        """Run EM (with ``n_init`` restarts) and keep the best solution."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < self.n_components:
            raise ValueError("X must be 2-D with at least n_components rows")
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            self._m_step(X, self._initial_resp(X, rng))
            prev = -np.inf
            hist: list[float] = []
            converged = False
            it = 0
            for it in range(1, self.max_iter + 1):
                ll, resp = self._e_step(X)
                hist.append(ll)
                self._m_step(X, resp)
                if abs(ll - prev) < self.tol:
                    converged = True
                    break
                prev = ll
            ll = self._e_step(X)[0]
            if best is None or ll > best[0]:
                best = (
                    ll,
                    self.weights_.copy(),
                    self.means_.copy(),
                    self.covariances_.copy(),
                    converged,
                    it,
                    hist,
                )
        ll, self.weights_, self.means_, self.covariances_, self.converged_, self.n_iter_, hist = best
        self.lower_bound_ = ll
        self.history_ = hist
        return self

    # --------------------------------------------------------------- inference
    def _check(self) -> None:
        if self.means_ is None:
            raise RuntimeError("model is not fitted")

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Per-sample log-likelihood ``log p(x)``; low values flag anomalies."""
        self._check()
        return logsumexp(self._weighted_log_prob(np.asarray(X, float)), axis=1)

    def score(self, X: np.ndarray) -> float:
        """Mean log-likelihood."""
        return float(self.score_samples(X).mean())

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Posterior responsibilities ``p(k | x)``."""
        self._check()
        return self._e_step(np.asarray(X, float))[1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Most probable component for each row."""
        return self.predict_proba(X).argmax(1)

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``n`` points; returns ``(X, component_labels)``."""
        self._check()
        K, d = self.means_.shape
        labels = rng.choice(K, size=n, p=self.weights_)
        full = expand_covariances(self.covariances_, self.covariance_type, K, d)
        X = np.empty((n, d))
        for k in range(K):
            idx = np.flatnonzero(labels == k)
            if idx.size:
                L = np.linalg.cholesky(full[k])
                X[idx] = self.means_[k] + rng.standard_normal((idx.size, d)) @ L.T
        return X, labels

    def anomaly_threshold(self, X: np.ndarray, contamination: float = 0.05) -> float:
        """Log-likelihood cut-off below which a fraction ``contamination`` of ``X`` lies."""
        return float(np.quantile(self.score_samples(X), contamination))

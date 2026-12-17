"""Split (inductive) conformal prediction for regression and classification."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .models import Ridge, QuantileLinear


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected quantile: the ceil((n+1)(1-alpha))-th smallest score.

    Returns ``inf`` when the sample is too small for the requested level.
    """
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


def _split(n: int, frac: float, rng: np.random.Generator):
    perm = rng.permutation(n)
    m = int(round(n * frac))
    return perm[:m], perm[m:]


class SplitConformalRegressor:
    """Split conformal intervals with absolute or locally-normalised residual scores."""

    def __init__(self, model_factory: Callable = Ridge, alpha: float = 0.1,
                 normalized: bool = False, train_frac: float = 0.5):
        self.model_factory, self.alpha = model_factory, alpha
        self.normalized, self.train_frac = normalized, train_frac
        self.q_: float = float("nan")

    @staticmethod
    def _sfeat(X: np.ndarray) -> np.ndarray:
        return np.hstack([X, np.abs(X)])

    def _sigma(self, X: np.ndarray) -> np.ndarray:
        if not self.normalized:
            return np.ones(len(X))
        return np.maximum(self.sigma_model_.predict(self._sfeat(X)), self.floor_)

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> "SplitConformalRegressor":
        tr, ca = _split(len(X), self.train_frac, rng)
        self.model_ = self.model_factory().fit(X[tr], y[tr])
        if self.normalized:
            # difficulty estimator: regress in-sample absolute residuals on x
            r_tr = np.abs(y[tr] - self.model_.predict(X[tr]))
            self.sigma_model_ = Ridge(1.0).fit(self._sfeat(X[tr]), r_tr)
            self.floor_ = 0.25 * float(r_tr.mean())  # keeps scores bounded where sigma-hat ~ 0
        scores = np.abs(y[ca] - self.model_.predict(X[ca])) / self._sigma(X[ca])
        self.scores_ = scores
        self.q_ = conformal_quantile(scores, self.alpha)
        return self

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, w = self.model_.predict(X), self.q_ * self._sigma(X)
        return mu - w, mu + w


class CQR:
    """Conformalised quantile regression (Romano, Patterson & Candes, 2019)."""

    def __init__(self, alpha: float = 0.1, train_frac: float = 0.5,
                 features: Callable[[np.ndarray], np.ndarray] | None = None):
        self.alpha, self.train_frac = alpha, train_frac
        self.features = features or (lambda X: X)
        self.q_ = float("nan")

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> "CQR":
        tr, ca = _split(len(X), self.train_frac, rng)
        F = self.features(X)
        self.lo_ = QuantileLinear(self.alpha / 2).fit(F[tr], y[tr])
        self.hi_ = QuantileLinear(1 - self.alpha / 2).fit(F[tr], y[tr])
        lo, hi = self.lo_.predict(F[ca]), self.hi_.predict(F[ca])
        self.q_ = conformal_quantile(np.maximum(lo - y[ca], y[ca] - hi), self.alpha)
        return self

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        F = self.features(X)
        lo, hi = self.lo_.predict(F), self.hi_.predict(F)
        return lo - self.q_, hi + self.q_


class SplitConformalClassifier:
    """Prediction sets from LAC (1 - p_y) or randomised APS scores.

    With ``mondrian=True`` a separate threshold is calibrated per true class,
    giving class-conditional coverage.
    """

    def __init__(self, model_factory: Callable, alpha: float = 0.1, score: str = "lac",
                 mondrian: bool = False, train_frac: float = 0.5):
        if score not in ("lac", "aps"):
            raise ValueError("score must be 'lac' or 'aps'")
        self.model_factory, self.alpha, self.score = model_factory, alpha, score
        self.mondrian, self.train_frac = mondrian, train_frac

    def _scores(self, P: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Score of every (x, label) pair, shape (n, K)."""
        if self.score == "lac":
            return 1.0 - P
        above = (P[:, None, :] * (P[:, None, :] > P[:, :, None])).sum(axis=2)
        return above + u[:, None] * P

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> "SplitConformalClassifier":
        tr, ca = _split(len(X), self.train_frac, rng)
        self.model_ = self.model_factory().fit(X[tr], y[tr])
        P = self.model_.predict_proba(X[ca])
        s = self._scores(P, rng.random(len(ca)))[np.arange(len(ca)), y[ca]]
        K = P.shape[1]
        self.q_global_ = conformal_quantile(s, self.alpha)
        self.q_class_ = np.array([conformal_quantile(s[y[ca] == k], self.alpha) for k in range(K)])
        return self

    def predict_set(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Boolean membership matrix of shape (n, K)."""
        P = self.model_.predict_proba(X)
        S = self._scores(P, rng.random(len(X)))
        q = self.q_class_[None, :] if self.mondrian else self.q_global_
        return S <= q

"""Base predictors used by the conformal wrappers."""
from __future__ import annotations

import numpy as np


def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((X.shape[0], 1)), X])


class Ridge:
    """Ridge regression with an unpenalised intercept (closed form)."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":
        Z = _add_bias(np.asarray(X, float))
        P = self.alpha * np.eye(Z.shape[1])
        P[0, 0] = 0.0
        self.coef_ = np.linalg.solve(Z.T @ Z + P + 1e-12 * np.eye(Z.shape[1]), Z.T @ y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _add_bias(np.asarray(X, float)) @ self.coef_


class QuantileLinear:
    """Linear quantile regression for level ``tau`` fitted by IRLS on the pinball loss."""

    def __init__(self, tau: float = 0.5, l2: float = 1e-3, iters: int = 60, eps: float = 1e-4):
        self.tau, self.l2, self.iters, self.eps = tau, l2, iters, eps
        self.coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileLinear":
        Z = _add_bias(np.asarray(X, float))
        P = self.l2 * np.eye(Z.shape[1])
        P[0, 0] = 0.0
        beta = np.linalg.solve(Z.T @ Z + P, Z.T @ y)
        for _ in range(self.iters):
            r = y - Z @ beta
            w = np.where(r >= 0, self.tau, 1 - self.tau) / np.maximum(np.abs(r), self.eps)
            A = Z.T @ (Z * w[:, None]) + P
            beta = np.linalg.solve(A, Z.T @ (w * y))
        self.coef_ = beta
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _add_bias(np.asarray(X, float)) @ self.coef_


class SoftmaxRegression:
    """Multinomial logistic regression trained with full-batch gradient descent."""

    def __init__(self, n_classes: int, l2: float = 1e-2, lr: float = 0.5, iters: int = 300):
        self.n_classes, self.l2, self.lr, self.iters = n_classes, l2, lr, iters
        self.W: np.ndarray | None = None

    @staticmethod
    def _softmax(a: np.ndarray) -> np.ndarray:
        a = a - a.max(axis=1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        Z = _add_bias(np.asarray(X, float))
        Y = np.eye(self.n_classes)[y]
        W = np.zeros((Z.shape[1], self.n_classes))
        for _ in range(self.iters):
            G = Z.T @ (self._softmax(Z @ W) - Y) / len(Z) + self.l2 * W
            W -= self.lr * G
        self.W = W
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(_add_bias(np.asarray(X, float)) @ self.W)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

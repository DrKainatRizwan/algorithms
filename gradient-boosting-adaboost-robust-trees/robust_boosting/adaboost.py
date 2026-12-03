"""Multi-class AdaBoost (SAMME) with weighted Gini trees."""

from __future__ import annotations

import numpy as np

from .tree import Tree


class AdaBoostClassifier:
    """SAMME boosting (Zhu et al., 2009); stumps by default (``max_depth=1``)."""

    def __init__(self, n_estimators: int = 50, max_depth: int = 1, learning_rate: float = 1.0) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.trees: list[Tree] = []
        self.alphas: list[float] = []
        self.classes_ = np.zeros(0, dtype=int)
        self.errors: list[float] = []
        self.bias = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaBoostClassifier":
        X = np.asarray(X, float)
        self.classes_, yi = np.unique(y, return_inverse=True)
        n, K = len(X), len(self.classes_)
        Y = np.eye(K)[yi]
        w = np.full(n, 1.0 / n)
        self.trees, self.alphas, self.errors = [], [], []
        for _ in range(self.n_estimators):
            tree = Tree(self.max_depth, min_child_weight=1e-12, reg_lambda=0.0)
            tree.fit(X, -w[:, None] * Y, w)
            pred = np.argmax(tree.predict(X), axis=1)
            miss = pred != yi
            err = float(w[miss].sum() / w.sum())
            self.errors.append(err)
            if err >= 1.0 - 1.0 / K:
                if not self.trees:
                    self.trees.append(tree)
                    self.alphas.append(1e-6)
                break
            alpha = self.learning_rate * (np.log((1 - err) / max(err, 1e-12)) + np.log(K - 1))
            alpha = min(alpha, 10.0)
            self.trees.append(tree)
            self.alphas.append(float(alpha))
            if err <= 1e-12:
                break
            w = w * np.exp(alpha * miss)
            w /= w.sum()
        return self

    def _votes(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        votes = np.zeros((len(X), len(self.classes_)))
        rows = np.arange(len(X))
        for t, a in zip(self.trees, self.alphas):
            votes[rows, np.argmax(t.predict(X), axis=1)] += a
        return votes

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Class votes; for two classes the signed vote difference (class 1 minus 0)."""
        v = self._votes(X)
        return v[:, 1] - v[:, 0] if v.shape[1] == 2 else v

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self._votes(X), axis=1)]

    def tree_leaf_scores(self) -> list[tuple[Tree, np.ndarray]]:
        """Signed vote contributed by each node (binary problems only)."""
        if len(self.classes_) != 2:
            raise ValueError("certification helpers need a binary problem")
        out = []
        for t, a in zip(self.trees, self.alphas):
            sign = np.where(t.value[:, 1] >= t.value[:, 0], 1.0, -1.0)
            out.append((t, a * sign))
        return out

"""Newton gradient boosting (XGBoost-style) for regression and binary labels."""

from __future__ import annotations

import numpy as np

from .losses import LogisticLoss, SquaredLoss, sigmoid
from .tree import Tree


class GradientBoosting:
    """Additive tree model fitted by second-order gradient boosting.

    Parameters mirror the usual ones: ``n_estimators`` rounds, shrinkage
    ``learning_rate``, row ``subsample`` and ``colsample`` fractions, L2 leaf
    regularisation ``reg_lambda`` and split penalty ``gamma``.  ``task`` is
    ``"binary"`` (labels 0/1) or ``"regression"``.
    """

    def __init__(
        self,
        task: str = "binary",
        n_estimators: int = 60,
        learning_rate: float = 0.2,
        max_depth: int = 3,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        min_child_weight: float = 1e-2,
        subsample: float = 1.0,
        colsample: float = 1.0,
        seed: int = 0,
    ) -> None:
        if task not in ("binary", "regression"):
            raise ValueError("task must be 'binary' or 'regression'")
        self.task = task
        self.loss_fn = LogisticLoss() if task == "binary" else SquaredLoss()
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed
        self.trees: list[Tree] = []
        self.bias = 0.0
        self.history: list[float] = []
        self.val_history: list[float] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        early_stopping: int | None = None,
    ) -> "GradientBoosting":
        """Fit the ensemble; optionally stop when validation loss stalls."""
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.trees, self.history, self.val_history = [], [], []
        self.bias = self.loss_fn.init_score(y)
        f = np.full(n, self.bias)
        fv = None
        if eval_set is not None:
            fv = np.full(len(eval_set[0]), self.bias)
        best, best_round = np.inf, 0
        for m in range(self.n_estimators):
            g, h = self.loss_fn.grad_hess(y, f)
            rows = np.arange(n)
            if self.subsample < 1.0:
                k = max(2, int(round(self.subsample * n)))
                rows = np.sort(rng.choice(n, size=k, replace=False))
            feats = np.arange(d)
            if self.colsample < 1.0:
                k = max(1, int(round(self.colsample * d)))
                feats = np.sort(rng.choice(d, size=k, replace=False))
            tree = Tree(self.max_depth, self.min_child_weight, self.reg_lambda, self.gamma)
            tree.fit(X[rows], g[rows, None], h[rows], feats)
            tree.value = tree.value * self.learning_rate
            self.trees.append(tree)
            f += tree.predict(X)[:, 0]
            self.history.append(self.loss_fn.loss(y, f))
            if fv is not None:
                fv += tree.predict(eval_set[0])[:, 0]
                vl = self.loss_fn.loss(np.asarray(eval_set[1], float), fv)
                self.val_history.append(vl)
                if vl < best - 1e-9:
                    best, best_round = vl, m
                elif early_stopping and m - best_round >= early_stopping:
                    self.trees = self.trees[: best_round + 1]
                    break
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Raw additive score (log-odds for ``binary``)."""
        X = np.asarray(X, float)
        out = np.full(len(X), self.bias)
        for t in self.trees:
            out += t.predict(X)[:, 0]
        return out

    def staged_decision_function(self, X: np.ndarray):
        """Yield the score after each boosting round."""
        X = np.asarray(X, float)
        out = np.full(len(X), self.bias)
        for t in self.trees:
            out = out + t.predict(X)[:, 0]
            yield out.copy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.decision_function(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        s = self.decision_function(X)
        return (s > 0).astype(int) if self.task == "binary" else s

    def feature_importance(self, n_features: int) -> np.ndarray:
        """Total split gain per feature, normalised to sum to one."""
        imp = np.zeros(n_features)
        for t in self.trees:
            for j, g in t.gain_by_feature.items():
                imp[j] += g
        total = imp.sum()
        return imp / total if total > 0 else imp

    def tree_leaf_scores(self) -> list[tuple[Tree, np.ndarray]]:
        """Per-tree scalar contribution of every node (used for certification)."""
        return [(t, t.value[:, 0]) for t in self.trees]

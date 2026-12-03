"""Second-order regression tree with exact greedy split finding.

The tree is fitted on per-sample gradient rows ``G`` (shape ``n x K``) and
scalar hessian weights ``H`` (shape ``n``).  A leaf holding sample set ``S``
takes the Newton value ``-sum(G_S) / (sum(H_S) + lambda)`` and a split is
scored with the XGBoost gain

    0.5 * (|G_L|^2/(H_L+l) + |G_R|^2/(H_R+l) - |G|^2/(H+l)) - gamma.

With ``G = -w * onehot(y)``, ``H = w`` and ``lambda = 0`` this is exactly the
weighted Gini criterion, so the same tree serves boosting and AdaBoost.
"""

from __future__ import annotations

import numpy as np


class Tree:
    """Binary decision tree stored as flat arrays (``x <= threshold`` goes left)."""

    def __init__(
        self,
        max_depth: int = 3,
        min_child_weight: float = 1e-3,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        min_samples_leaf: int = 1,
    ) -> None:
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_samples_leaf = min_samples_leaf
        self.feature = np.zeros(0, dtype=int)
        self.threshold = np.zeros(0)
        self.left = np.zeros(0, dtype=int)
        self.right = np.zeros(0, dtype=int)
        self.value = np.zeros((0, 1))
        self.gain_by_feature: dict[int, float] = {}

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X: np.ndarray,
        G: np.ndarray,
        H: np.ndarray,
        features: np.ndarray | None = None,
    ) -> "Tree":
        """Grow the tree on gradients ``G`` (n x K) and hessians ``H`` (n)."""
        G = G.reshape(len(X), -1)
        feats = np.arange(X.shape[1]) if features is None else np.asarray(features)
        self._feature: list[int] = []
        self._threshold: list[float] = []
        self._left: list[int] = []
        self._right: list[int] = []
        self._value: list[np.ndarray] = []
        self.gain_by_feature = {}
        self._grow(X, G, H, np.arange(len(X)), 0, feats)
        self.feature = np.array(self._feature, dtype=int)
        self.threshold = np.array(self._threshold)
        self.left = np.array(self._left, dtype=int)
        self.right = np.array(self._right, dtype=int)
        self.value = np.array(self._value)
        return self

    def _new_node(self, value: np.ndarray) -> int:
        self._feature.append(-1)
        self._threshold.append(0.0)
        self._left.append(-1)
        self._right.append(-1)
        self._value.append(value)
        return len(self._feature) - 1

    def _grow(self, X, G, H, idx, depth, feats) -> int:
        g_sum = G[idx].sum(axis=0)
        h_sum = H[idx].sum()
        node = self._new_node(-g_sum / (h_sum + self.reg_lambda))
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return node
        split = self._best_split(X, G, H, idx, feats, g_sum, h_sum)
        if split is None:
            return node
        j, thr, gain = split
        mask = X[idx, j] <= thr
        self._feature[node] = j
        self._threshold[node] = thr
        self.gain_by_feature[j] = self.gain_by_feature.get(j, 0.0) + gain
        self._left[node] = self._grow(X, G, H, idx[mask], depth + 1, feats)
        self._right[node] = self._grow(X, G, H, idx[~mask], depth + 1, feats)
        return node

    def _best_split(self, X, G, H, idx, feats, g_sum, h_sum):
        lam = self.reg_lambda
        parent = float(g_sum @ g_sum) / (h_sum + lam)
        best: tuple[int, float, float] | None = None
        best_gain = 0.0
        msl = self.min_samples_leaf
        n = len(idx)
        for j in feats:
            order = idx[np.argsort(X[idx, j], kind="stable")]
            xs = X[order, j]
            cg = np.cumsum(G[order], axis=0)[:-1]
            ch = np.cumsum(H[order])[:-1]
            gl, hl = cg, ch
            gr, hr = g_sum - cg, h_sum - ch
            valid = xs[:-1] < xs[1:]
            valid &= (hl >= self.min_child_weight) & (hr >= self.min_child_weight)
            pos = np.arange(1, n)
            valid &= (pos >= msl) & (n - pos >= msl)
            if not valid.any():
                continue
            score = (gl**2).sum(1) / (hl + lam) + (gr**2).sum(1) / (hr + lam)
            gain = 0.5 * (score - parent) - self.gamma
            gain[~valid] = -np.inf
            k = int(np.argmax(gain))
            if gain[k] > best_gain + 1e-12:
                thr = 0.5 * (xs[k] + xs[k + 1])
                if thr >= xs[k + 1]:
                    thr = xs[k]
                best_gain = float(gain[k])
                best = (int(j), float(thr), best_gain)
        return best

    # -------------------------------------------------------------- predict
    def apply(self, X: np.ndarray) -> np.ndarray:
        """Return the leaf index reached by every row of ``X``."""
        node = np.zeros(len(X), dtype=int)
        rows = np.arange(len(X))
        while True:
            f = self.feature[node]
            active = f >= 0
            if not active.any():
                return node
            r = rows[active]
            go_left = X[r, f[active]] <= self.threshold[node[active]]
            node[r] = np.where(go_left, self.left[node[r]], self.right[node[r]])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Leaf values for each row, shape ``n x K``."""
        return self.value[self.apply(X)]

    @property
    def n_nodes(self) -> int:
        return len(self.feature)

    @property
    def n_leaves(self) -> int:
        return int((self.feature < 0).sum())

    @property
    def depth(self) -> int:
        def d(i: int) -> int:
            return 0 if self.feature[i] < 0 else 1 + max(d(self.left[i]), d(self.right[i]))

        return d(0)

    def thresholds_by_feature(self) -> dict[int, list[float]]:
        out: dict[int, list[float]] = {}
        for f, t in zip(self.feature, self.threshold):
            if f >= 0:
                out.setdefault(int(f), []).append(float(t))
        return out

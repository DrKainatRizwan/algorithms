"""Exact unlearning: algebraic downdates and SISA sharded training.

*Exact* means the result is what training without the deleted points would have
produced, so no statistical certificate is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .objective import sigmoid


class RidgeUnlearner:
    """Ridge regression with Woodbury downdates of the inverse Gram matrix.

    Deleting ``k`` points costs ``O(k d^2 + k^3)`` independent of ``n``.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, lam: float = 1.0) -> None:
        if lam <= 0:
            raise ValueError("lam must be positive")
        d = X.shape[1]
        self.P = np.linalg.inv(X.T @ X + lam * np.eye(d))
        self.moment = X.T @ y
        self.w = self.P @ self.moment

    def forget(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Remove the rows ``(X, y)``, which must have been part of the fit."""
        X = np.atleast_2d(X)
        y = np.atleast_1d(y)
        PXt = self.P @ X.T
        core = np.eye(X.shape[0]) - X @ PXt
        self.P = self.P + PXt @ np.linalg.solve(core, PXt.T)
        self.P = 0.5 * (self.P + self.P.T)
        self.moment = self.moment - X.T @ y
        self.w = self.P @ self.moment
        return self.w


@dataclass(frozen=True)
class UnlearnCost:
    """Work done by one unlearning request."""

    shards_retrained: int
    gradient_evaluations: int


class SISAEnsemble:
    """Sharded, Isolated, Sliced, Aggregated training (Bourtoule et al. 2021).

    Each shard trains its own logistic model incrementally: after stage ``j`` it
    has seen slices ``0..j`` and a checkpoint is stored.  Deleting a point in
    slice ``k`` rolls its shard back to the checkpoint before ``k``.
    Mini-batch order depends only on ``(seed, shard, stage)`` and the surviving
    points, which makes unlearning bit-for-bit equal to retraining.
    """

    def __init__(
        self,
        shards: int = 4,
        slices: int = 4,
        epochs: int = 5,
        batch: int = 32,
        lr: float = 2.0,
        l2: float = 1e-3,
        seed: int = 0,
    ) -> None:
        if min(shards, slices, epochs, batch) < 1:
            raise ValueError("shards, slices, epochs and batch must be positive")
        self.shards, self.slices = shards, slices
        self.epochs, self.batch = epochs, batch
        self.lr, self.l2, self.seed = lr, l2, seed

    def fit(self, data: Dataset, removed: tuple[int, ...] = ()) -> "SISAEnsemble":
        """Train all shards.

        Args:
            data: full dataset.
            removed: indices excluded from training.  Shard and slice placement
                is still computed over the full index range, so the placement of
                surviving points does not change.
        """
        self.data = data
        order = np.random.default_rng(self.seed).permutation(len(data))
        self.layout = [
            [part.copy() for part in np.array_split(shard, self.slices)]
            for shard in np.array_split(order, self.shards)
        ]
        self.location = {
            int(i): (s, k)
            for s, parts in enumerate(self.layout)
            for k, part in enumerate(parts)
            for i in part
        }
        self.removed: set[int] = set()
        self._drop(removed)
        self.checkpoints = [
            [np.zeros(data.dim) for _ in range(self.slices + 1)]
            for _ in range(self.shards)
        ]
        self.training_cost = sum(self._train_shard(s, 0) for s in range(self.shards))
        return self

    def _drop(self, indices: tuple[int, ...] | list[int]) -> dict[int, int]:
        """Delete points from the layout; return earliest dirty slice per shard."""
        dirty: dict[int, int] = {}
        for i in indices:
            i = int(i)
            if i in self.removed or i not in self.location:
                raise KeyError(f"point {i} is not in the training set")
            s, k = self.location[i]
            self.layout[s][k] = self.layout[s][k][self.layout[s][k] != i]
            self.removed.add(i)
            dirty[s] = min(k, dirty.get(s, k))
        return dirty

    def _train_shard(self, shard: int, start: int) -> int:
        """Train stages ``start..slices-1``; return gradient evaluations."""
        w = self.checkpoints[shard][start].copy()
        cost = 0
        for stage in range(start, self.slices):
            seen = np.concatenate(self.layout[shard][: stage + 1])
            rng = np.random.default_rng([self.seed, shard, stage])
            for _ in range(self.epochs):
                perm = rng.permutation(seen)
                for lo in range(0, perm.size, self.batch):
                    idx = perm[lo : lo + self.batch]
                    X, y = self.data.X[idx], self.data.y[idx]
                    g = -(y * sigmoid(-y * (X @ w))) @ X / idx.size + self.l2 * w
                    w -= self.lr * g
            cost += self.epochs * seen.size
            self.checkpoints[shard][stage + 1] = w.copy()
        return cost

    def unlearn(self, indices: list[int]) -> UnlearnCost:
        """Delete points and retrain only the affected shard suffixes."""
        if len(set(indices)) != len(indices):
            raise ValueError("duplicate indices in request")
        missing = [i for i in indices if i in self.removed or i not in self.location]
        if missing:
            raise KeyError(f"points not in the training set: {missing}")
        dirty = self._drop(indices)
        cost = sum(self._train_shard(s, k) for s, k in dirty.items())
        return UnlearnCost(len(dirty), cost)

    @property
    def weights(self) -> np.ndarray:
        """Final weights of every shard model, one per row."""
        return np.array([c[-1] for c in self.checkpoints])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average probability of the positive class across shards."""
        return sigmoid(X @ self.weights.T).mean(axis=1)

    def accuracy(self, data: Dataset) -> float:
        """Accuracy of the aggregated prediction."""
        pred = np.where(self.predict_proba(data.X) >= 0.5, 1.0, -1.0)
        return float(np.mean(pred == data.y))


def expected_affected_shards(shards: int, requests: int) -> float:
    """Expected number of shards hit by uniformly placed deletion requests."""
    return shards * (1.0 - (1.0 - 1.0 / shards) ** requests)

"""Certified data removal by a Newton update (Guo et al., ICML 2020).

A model trained with a Gaussian linear perturbation ``b ~ N(0, sigma^2 I)`` is
updated in closed form when points are deleted.  The update is not exact, but
the norm of the gradient left over on the retained data is bounded.  While the
accumulated bound stays below ``sigma * eps / c`` with
``c = sqrt(2 ln(1.5 / delta))``, the released weights are (eps, delta)
indistinguishable from retraining from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .objective import LogisticObjective

# Lipschitz constant used for the second derivative of the logistic loss.
GAMMA = 0.25


@dataclass(frozen=True)
class RemovalReport:
    """Outcome of one deletion request."""

    removed: int
    residual_bound: float
    accumulated: float
    retrained: bool


def worst_case_residual_bound(n: int, lam: float, group: int = 1) -> float:
    """Data-independent residual bound for deleting ``group`` of ``n`` points.

    Assumes ``||x|| <= 1`` so that per-sample gradients have norm at most one.
    """
    if not 0 < group < n:
        raise ValueError("group must satisfy 0 < group < n")
    return 4.0 * GAMMA * group**2 / (lam**2 * (n - group))


class CertifiedRemover:
    """Logistic regression that supports certified deletion requests."""

    def __init__(
        self,
        data: Dataset,
        lam: float = 1e-2,
        sigma: float = 0.1,
        eps: float = 1.0,
        delta: float = 1e-4,
        seed: int = 0,
    ) -> None:
        if np.linalg.norm(data.X, axis=1).max() > 1.0 + 1e-9:
            raise ValueError("certification requires ||x|| <= 1")
        if sigma <= 0 or eps <= 0 or not 0 < delta < 1:
            raise ValueError("need sigma > 0, eps > 0 and 0 < delta < 1")
        self.data = data
        self.objective = LogisticObjective(lam)
        self.sigma, self.eps, self.delta = sigma, eps, delta
        self._rng = np.random.default_rng(seed)
        self.active = np.ones(len(data), dtype=bool)
        self.retrain_count = 0
        self._train()

    @property
    def budget(self) -> float:
        """Largest total gradient residual that keeps the certificate valid."""
        return self.sigma * self.eps / np.sqrt(2.0 * np.log(1.5 / self.delta))

    @property
    def retained(self) -> Dataset:
        """Training points that have not been deleted."""
        return self.data.subset(self.active)

    def _train(self) -> None:
        """Fit from scratch with fresh noise and reset the accumulator."""
        self.b = self.sigma * self._rng.standard_normal(self.data.dim)
        self.w = self.objective.fit(self.retained, self.b)
        self.accumulated = 0.0

    def gradient_residual(self) -> float:
        """True norm of the perturbed gradient on the retained data."""
        g = self.objective.gradient(self.w, self.retained, self.b)
        return float(np.linalg.norm(g))

    def remove(self, indices: np.ndarray | list[int]) -> RemovalReport:
        """Delete a batch of points, retraining only if the budget runs out."""
        indices = np.unique(np.asarray(indices, dtype=int))
        if indices.size == 0 or not np.all(self.active[indices]):
            raise ValueError("indices must be non-empty and still present")
        if self.active.sum() - indices.size < 1:
            raise ValueError("cannot delete the whole training set")
        group = self.data.subset(indices)
        obj = self.objective
        delta = obj.sample_gradients(self.w, group).sum(axis=0)
        delta += obj.lam * len(group) * self.w

        self.active[indices] = False
        retained = self.retained
        step = np.linalg.solve(obj.hessian(self.w, retained), delta)
        bound = float(
            GAMMA
            * np.linalg.norm(retained.X, 2)
            * np.linalg.norm(step)
            * np.linalg.norm(retained.X @ step)
        )
        if self.accumulated + bound > self.budget:
            self._train()
            self.retrain_count += 1
            return RemovalReport(indices.size, bound, 0.0, True)
        self.w = self.w + step
        self.accumulated += bound
        return RemovalReport(indices.size, bound, self.accumulated, False)

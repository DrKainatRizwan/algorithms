"""L2-regularised logistic regression solved to high precision.

The training objective follows Guo et al. (2020)::

    L(w; D) = sum_i [ log(1 + exp(-y_i w.x_i)) + (lam / 2) ||w||^2 ] + b.w

where ``b`` is an optional random linear term (objective perturbation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0.0, -z))


@dataclass(frozen=True)
class LogisticObjective:
    """Regularised logistic loss with per-sample penalty ``lam``."""

    lam: float = 1e-2

    def __post_init__(self) -> None:
        if self.lam <= 0:
            raise ValueError("lam must be positive")

    def losses(self, w: np.ndarray, data: Dataset) -> np.ndarray:
        """Unregularised loss of each sample."""
        return np.logaddexp(0.0, -data.y * (data.X @ w))

    def value(self, w: np.ndarray, data: Dataset, b: np.ndarray | None = None) -> float:
        """Full objective ``L(w; D)``."""
        total = self.losses(w, data).sum() + 0.5 * self.lam * len(data) * (w @ w)
        if b is not None:
            total += b @ w
        return float(total)

    def sample_gradients(self, w: np.ndarray, data: Dataset) -> np.ndarray:
        """Matrix whose row ``i`` is the gradient of sample ``i``'s data loss."""
        coeff = -data.y * sigmoid(-data.y * (data.X @ w))
        return coeff[:, None] * data.X

    def gradient(
        self, w: np.ndarray, data: Dataset, b: np.ndarray | None = None
    ) -> np.ndarray:
        """Gradient of the full objective."""
        g = self.sample_gradients(w, data).sum(axis=0) + self.lam * len(data) * w
        return g if b is None else g + b

    def curvature(self, w: np.ndarray, data: Dataset) -> np.ndarray:
        """Second derivative of each sample loss with respect to its margin."""
        p = sigmoid(data.X @ w)
        return p * (1.0 - p)

    def hessian(self, w: np.ndarray, data: Dataset) -> np.ndarray:
        """Dense Hessian of the full objective."""
        H = (data.X * self.curvature(w, data)[:, None]).T @ data.X
        H[np.diag_indices_from(H)] += self.lam * len(data)
        return H

    def fit(
        self,
        data: Dataset,
        b: np.ndarray | None = None,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> np.ndarray:
        """Minimise the objective with damped Newton iterations.

        Args:
            data: training set.
            b: optional linear perturbation.
            tol: stop once the gradient norm falls below this value.
            max_iter: iteration cap.

        Raises:
            RuntimeError: if the tolerance is not reached.
        """
        w = np.zeros(data.dim)
        for _ in range(max_iter):
            g = self.gradient(w, data, b)
            if np.linalg.norm(g) < tol:
                return w
            step = np.linalg.solve(self.hessian(w, data), g)
            current, slope, t = self.value(w, data, b), g @ step, 1.0
            # Armijo backtracking; near the optimum the full step is accepted.
            while (
                t > 1e-8
                and slope > 1e-12
                and self.value(w - t * step, data, b) > current - 0.25 * t * slope
            ):
                t *= 0.5
            w = w - t * step
        raise RuntimeError("Newton solver did not converge")

    def accuracy(self, w: np.ndarray, data: Dataset) -> float:
        """Fraction of samples classified correctly."""
        return float(np.mean(np.where(data.X @ w >= 0, 1.0, -1.0) == data.y))


def gradient_ascent_unlearn(
    objective: LogisticObjective,
    w: np.ndarray,
    forget: Dataset,
    step: float,
    iterations: int,
) -> np.ndarray:
    """Heuristic baseline: climb the loss of the forget set (no guarantee)."""
    w = w.copy()
    for _ in range(iterations):
        w += step * objective.sample_gradients(w, forget).sum(axis=0)
    return w

"""Synthetic data for unlearning experiments.

All feature vectors are scaled into the unit ball, which is the normalisation
assumed by the certified-removal bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """A binary classification dataset with labels in ``{-1, +1}``."""

    X: np.ndarray
    y: np.ndarray

    def __post_init__(self) -> None:
        if self.X.ndim != 2 or self.y.shape != (self.X.shape[0],):
            raise ValueError("X must be (n, d) and y must be (n,)")
        if not np.all(np.isin(self.y, (-1.0, 1.0))):
            raise ValueError("labels must be -1 or +1")

    def __len__(self) -> int:
        return self.X.shape[0]

    @property
    def dim(self) -> int:
        """Number of features."""
        return self.X.shape[1]

    def subset(self, index: np.ndarray) -> "Dataset":
        """Rows selected by an integer or boolean index."""
        return Dataset(self.X[index], self.y[index])

    def without(self, removed: np.ndarray) -> "Dataset":
        """All rows except the integer indices in ``removed``."""
        keep = np.ones(len(self), dtype=bool)
        keep[np.asarray(removed, dtype=int)] = False
        return self.subset(keep)


def make_classification(
    n: int, dim: int, rng: np.random.Generator, separation: float = 2.0
) -> Dataset:
    """Two Gaussian classes separated along a random direction.

    Args:
        n: number of samples.
        dim: feature dimension.
        rng: random generator.
        separation: distance between the class means in noise standard deviations.

    Returns:
        A dataset with every row rescaled so that ``max ||x|| == 1``.
    """
    direction = rng.standard_normal(dim)
    direction /= np.linalg.norm(direction)
    y = rng.choice(np.array([-1.0, 1.0]), size=n)
    X = rng.standard_normal((n, dim)) + 0.5 * separation * y[:, None] * direction
    X /= np.linalg.norm(X, axis=1).max()
    return Dataset(X, y)


def flip_labels(data: Dataset, index: np.ndarray) -> Dataset:
    """Copy of ``data`` with the labels at ``index`` negated (canary points)."""
    y = data.y.copy()
    y[np.asarray(index, dtype=int)] *= -1.0
    return Dataset(data.X, y)

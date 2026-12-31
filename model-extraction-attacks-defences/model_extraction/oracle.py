"""Query-counting black-box access to a victim model."""

from __future__ import annotations

from typing import Callable

import numpy as np

Predict = Callable[[np.ndarray], np.ndarray]


class QueryBudgetExceeded(RuntimeError):
    """Raised when an attack asks for more predictions than allowed."""


class Oracle:
    """Wrap a batched prediction function and count the rows it is asked to score.

    Attacks only ever see this object, which keeps the threat model honest: no
    access to parameters, gradients or training data.
    """

    def __init__(self, predict: Predict, budget: int | None = None) -> None:
        self._predict = predict
        self.budget = budget
        self.queries = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Score a batch of shape ``(n, d)``."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if self.budget is not None and self.queries + len(x) > self.budget:
            raise QueryBudgetExceeded(f"budget of {self.budget} queries exhausted")
        self.queries += len(x)
        return self._predict(x)

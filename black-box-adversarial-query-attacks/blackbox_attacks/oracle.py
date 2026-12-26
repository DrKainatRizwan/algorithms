"""The only interface through which an attacker may observe the victim."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .models import softmax


class Classifier(Protocol):
    """Anything that maps a batch of inputs to class logits."""

    def logits(self, x: np.ndarray) -> np.ndarray: ...


class QueryBudgetExceeded(RuntimeError):
    """Raised when a request would exceed the query budget."""


class Oracle:
    """Query-counting wrapper around a classifier.

    Every row of every batch costs one query. A batch that does not fit in the
    remaining budget is rejected as a whole and costs nothing.
    """

    def __init__(self, model: Classifier, budget: int | None = None) -> None:
        self.model = model
        self.budget = budget
        self.queries = 0

    def _charge(self, n: int) -> None:
        if self.budget is not None and self.queries + n > self.budget:
            raise QueryBudgetExceeded(f"budget of {self.budget} queries exhausted")
        self.queries += n

    def _respond(self, x: np.ndarray) -> np.ndarray:
        return self.model.logits(x)

    def scores(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities (score-based threat model)."""
        x = np.atleast_2d(x)
        self._charge(len(x))
        return softmax(self._respond(x))

    def labels(self, x: np.ndarray) -> np.ndarray:
        """Top-1 labels only (decision-based threat model)."""
        x = np.atleast_2d(x)
        self._charge(len(x))
        return self._respond(x).argmax(axis=1)

    def margin(self, x: np.ndarray, y: int) -> np.ndarray:
        """``log p_y - max_{k != y} log p_k``; negative means misclassified."""
        logp = np.log(self.scores(x) + 1e-30)
        others = logp.copy()
        others[:, y] = -np.inf
        return logp[:, y] - others.max(axis=1)


@dataclass
class AttackResult:
    """Outcome of attacking a single input."""

    x_adv: np.ndarray
    success: bool
    queries: int
    linf: float
    l2: float
    history: list[tuple[int, float]] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        x: np.ndarray,
        x_adv: np.ndarray,
        success: bool,
        queries: int,
        history: list[tuple[int, float]] | None = None,
    ) -> "AttackResult":
        """Construct a result and compute the perturbation norms."""
        d = x_adv - x
        return cls(
            x_adv=x_adv,
            success=success,
            queries=queries,
            linf=float(np.abs(d).max()),
            l2=float(np.linalg.norm(d)),
            history=history or [],
        )

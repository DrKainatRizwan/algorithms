"""Shared result container and a budgeted, history-tracking objective wrapper."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Objective = Callable[[np.ndarray], float]


class BudgetExhausted(Exception):
    """Raised internally when the evaluation budget is used up."""


@dataclass
class Result:
    """Outcome of a derivative-free minimisation."""

    x: np.ndarray
    fun: float
    nfev: int
    nit: int
    success: bool
    message: str
    history: list[float] = field(default_factory=list)  # best-so-far per evaluation


class CountedObjective:
    """Wraps ``f`` to count evaluations, track the incumbent and enforce a budget."""

    def __init__(self, f: Objective, max_evals: int) -> None:
        self.f = f
        self.max_evals = max_evals
        self.nfev = 0
        self.best_x: np.ndarray | None = None
        self.best_f = np.inf
        self.history: list[float] = []

    def __call__(self, x: np.ndarray) -> float:
        if self.nfev >= self.max_evals:
            raise BudgetExhausted
        x = np.asarray(x, dtype=float)
        v = float(self.f(x))
        if not np.isfinite(v):
            v = np.inf
        self.nfev += 1
        if v < self.best_f:
            self.best_f, self.best_x = v, x.copy()
        self.history.append(self.best_f)
        return v

    def result(self, nit: int, success: bool, message: str) -> Result:
        assert self.best_x is not None
        return Result(self.best_x, self.best_f, self.nfev, nit, success, message, self.history)

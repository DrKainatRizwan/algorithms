"""Bookkeeping shared by all search strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Evaluation:
    """One (configuration, budget) measurement."""

    trial_id: int
    config: dict[str, Any]
    budget: float
    loss: float
    cost: float          # resource actually spent for this call (incremental if resuming)
    bracket: int = 0
    rung: int = 0


@dataclass
class SearchResult:
    """Outcome of a search run."""

    evaluations: list[Evaluation] = field(default_factory=list)
    max_budget: float = 0.0

    @property
    def total_cost(self) -> float:
        return float(sum(e.cost for e in self.evaluations))

    @property
    def n_trials(self) -> int:
        return len({e.trial_id for e in self.evaluations})

    def best(self) -> Evaluation:
        """Best evaluation at the largest budget reached by any trial.

        Losses at different budgets are not comparable, so the incumbent is
        chosen among the highest-fidelity observations only.
        """
        if not self.evaluations:
            raise ValueError("no evaluations recorded")
        top = max(e.budget for e in self.evaluations)
        return min((e for e in self.evaluations if e.budget == top), key=lambda e: e.loss)

    def incumbent_trace(self) -> list[tuple[float, float]]:
        """(cumulative cost, best full-budget loss so far) after each full-budget evaluation."""
        trace: list[tuple[float, float]] = []
        spent, best = 0.0, float("inf")
        for e in self.evaluations:
            spent += e.cost
            if e.budget >= self.max_budget and e.loss < best:
                best = e.loss
                trace.append((spent, best))
        return trace

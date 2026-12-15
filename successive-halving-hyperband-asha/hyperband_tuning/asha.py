"""Asynchronous Successive Halving (ASHA) with a discrete-event worker simulation."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np

from .objectives import Objective
from .results import Evaluation, SearchResult


@dataclass
class ASHAStats:
    """Scheduling statistics of a simulated run."""

    makespan: float
    busy_time: float
    n_workers: int
    jobs: int
    promotions: int
    last_launch: float = 0.0
    steady_busy: float = 0.0   # busy time inside [0, last_launch]

    @property
    def utilisation(self) -> float:
        """Overall utilisation including the final drain phase."""
        return self.busy_time / (self.makespan * self.n_workers) if self.makespan > 0 else 0.0

    @property
    def steady_utilisation(self) -> float:
        """Utilisation until the last job was launched (excludes the drain tail)."""
        return self.steady_busy / (self.last_launch * self.n_workers) if self.last_launch > 0 else 1.0


def _rung_budgets(min_budget: float, max_budget: float, eta: int) -> list[float]:
    out, r = [], min_budget
    while r <= max_budget * (1 + 1e-9):
        out.append(min(r, max_budget))
        r *= eta
    return out


def asha(objective: Objective, n_workers: int, min_budget: float, eta: int = 3,
         rng: np.random.Generator | None = None, max_jobs: int = 200,
         max_trials: int | None = None) -> tuple[SearchResult, ASHAStats]:
    """Simulate ASHA (Li et al., 2020) on ``n_workers`` parallel workers.

    A job trains one trial up to the next rung budget and takes simulated time
    equal to the incremental budget.  Whenever a worker frees up it asks for work:

    1. look from the top rung downward for a trial that is in the best ``1/eta``
       fraction of its rung and has not been promoted yet -> promote it;
    2. otherwise sample a fresh configuration into the bottom rung.

    There is no synchronisation barrier, so workers never idle waiting for a rung.
    """
    if rng is None:
        raise ValueError("rng required")
    if n_workers < 1 or eta < 2:
        raise ValueError("need n_workers >= 1 and eta >= 2")
    budgets = _rung_budgets(min_budget, objective.max_budget, eta)
    top = len(budgets) - 1
    rungs: list[dict[int, float]] = [dict() for _ in budgets]   # trial -> loss at that rung
    promoted: list[set[int]] = [set() for _ in budgets]
    configs: list[dict[str, Any]] = []
    res = SearchResult(max_budget=objective.max_budget)
    stats = ASHAStats(0.0, 0.0, n_workers, 0, 0)

    def get_job() -> tuple[int, int] | None:
        """Return (trial_id, target rung) or None."""
        for k in range(top - 1, -1, -1):
            ranked = sorted(rungs[k].items(), key=lambda t: (t[1], t[0]))
            for tid, _ in ranked[: len(ranked) // eta]:
                if tid not in promoted[k]:
                    promoted[k].add(tid)
                    stats.promotions += 1
                    return tid, k + 1
        if max_trials is not None and len(configs) >= max_trials:
            return None
        configs.append(objective.space.sample(rng))
        return len(configs) - 1, 0

    spans: list[tuple[float, float]] = []
    events: list[tuple[float, int, int, int]] = []  # (finish time, seq, trial, rung)
    seq = 0
    free = list(range(n_workers))
    now = 0.0
    launched = 0

    def launch(t: float) -> None:
        nonlocal seq, launched
        job = get_job()
        if job is None:
            return
        tid, rung = job
        prev = budgets[rung - 1] if rung > 0 else 0.0
        dur = budgets[rung] - prev
        heapq.heappush(events, (t + dur, seq, tid, rung))
        seq += 1
        launched += 1
        stats.busy_time += dur
        stats.last_launch = max(stats.last_launch, t)
        spans.append((t, t + dur))

    while free and launched < max_jobs:
        free.pop()
        launch(0.0)
    while events:
        now, _, tid, rung = heapq.heappop(events)
        loss = objective(configs[tid], budgets[rung])
        prev = budgets[rung - 1] if rung > 0 else 0.0
        res.evaluations.append(Evaluation(tid, configs[tid], budgets[rung], loss,
                                          budgets[rung] - prev, bracket=0, rung=rung))
        rungs[rung][tid] = loss
        stats.jobs += 1
        if launched < max_jobs:
            launch(now)
    stats.makespan = now
    stats.steady_busy = sum(max(0.0, min(b, stats.last_launch) - a) for a, b in spans)
    return res, stats


def sync_sha_makespan(n_configs: int, min_budget: float, max_budget: float,
                      eta: int, n_workers: int) -> float:
    """Makespan of *synchronous* SHA on ``n_workers`` (barrier after each rung).

    Jobs of a rung have equal duration, so greedy list scheduling gives
    ``ceil(n_i / workers) * duration_i`` per rung.
    """
    from .halving import bracket_schedule
    total, prev = 0.0, 0.0
    for n_i, r_i in bracket_schedule(n_configs, min_budget, max_budget, eta):
        waves = -(-n_i // n_workers)
        total += waves * (r_i - prev)
        prev = r_i
    return total

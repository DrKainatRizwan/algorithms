"""Instance generators, worst-case families and empirical ratio studies."""
from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import mean

from .binpacking import (best_fit_decreasing, first_fit, first_fit_decreasing,
                         next_fit, optimal_bins)
from .scheduling import list_scheduling, lpt, makespan, multifit, optimal_makespan


def harmonic(n: int) -> float:
    """n-th harmonic number."""
    return sum(1.0 / k for k in range(1, n + 1))


def random_items(n: int, rng: random.Random, lo: float = 0.1, hi: float = 0.7) -> list[float]:
    # sizes on a 1/100 grid keep float comparisons tidy
    return [rng.randint(int(lo * 100), int(hi * 100)) / 100 for _ in range(n)]


def graham_worst_case(m: int) -> list[float]:
    """m(m-1) unit jobs followed by one job of length m: list scheduling
    attains 2 - 1/m while OPT = m."""
    return [1.0] * (m * (m - 1)) + [float(m)]


def lpt_worst_case(m: int) -> list[float]:
    """Graham's tight LPT family: two jobs each of sizes 2m-1 .. m+1, plus three of size m.
    LPT = 4m-1, OPT = 3m."""
    jobs: list[float] = []
    for s in range(2 * m - 1, m, -1):
        jobs += [float(s)] * 2
    jobs += [float(m)] * 3
    return jobs


@dataclass
class RatioReport:
    name: str
    mean: float
    worst: float
    trials: int


def ratio_study(n_items: int = 12, trials: int = 60, seed: int = 0,
                machines: int = 3) -> dict[str, RatioReport]:
    """Empirical ratios against exact optima on random instances."""
    rng = random.Random(seed)
    bins: dict[str, list[float]] = {"next_fit": [], "first_fit": [], "ffd": [], "bfd": []}
    sched: dict[str, list[float]] = {"list": [], "lpt": [], "multifit": []}
    for _ in range(trials):
        items = random_items(n_items, rng)
        opt = optimal_bins(items)
        bins["next_fit"].append(len(next_fit(items)) / opt)
        bins["first_fit"].append(len(first_fit(items)) / opt)
        bins["ffd"].append(len(first_fit_decreasing(items)) / opt)
        bins["bfd"].append(len(best_fit_decreasing(items)) / opt)
        jobs = [float(rng.randint(1, 30)) for _ in range(n_items)]
        o = optimal_makespan(jobs, machines)
        sched["list"].append(makespan(jobs, list_scheduling(jobs, machines)) / o)
        sched["lpt"].append(makespan(jobs, lpt(jobs, machines)) / o)
        sched["multifit"].append(makespan(jobs, multifit(jobs, machines)) / o)
    out = {}
    for group, prefix in ((bins, "binpack/"), (sched, "sched/")):
        for k, v in group.items():
            out[prefix + k] = RatioReport(prefix + k, mean(v), max(v), len(v))
    return out

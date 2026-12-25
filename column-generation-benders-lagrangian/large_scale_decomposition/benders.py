"""Benders decomposition (the L-shaped method) for two-stage mixed-binary programs.

The problem solved is::

    min  f @ y + sum_s p_s * Q_s(y)        y binary,  G y >= g
    Q_s(y) = min { q @ x : W x >= h_s - T_s y,  x >= 0 },   q >= 0
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mip import solve_mip
from .simplex import solve_lp


@dataclass
class TwoStageProblem:
    """Data of a two-stage program with fixed recourse matrix ``w``."""

    f: np.ndarray
    q: np.ndarray
    w: np.ndarray
    h: list[np.ndarray]
    t: list[np.ndarray]
    prob: np.ndarray
    g_mat: np.ndarray | None = None
    g_rhs: np.ndarray | None = None

    def __post_init__(self) -> None:
        if np.any(self.q < 0):
            raise ValueError("recourse costs must be non-negative")
        if self.g_mat is None or self.g_rhs is None:
            self.g_mat = np.zeros((0, len(self.f)))
            self.g_rhs = np.zeros(0)

    @property
    def scenarios(self) -> int:
        return len(self.h)

    def recourse(self, y: np.ndarray, s: int) -> float:
        """Second-stage cost of scenario ``s`` (``inf`` if infeasible)."""
        return solve_lp(self.q, self.w, self.h[s] - self.t[s] @ y, ">=").objective

    def evaluate(self, y: np.ndarray) -> float:
        """True objective value of a first-stage decision."""
        total = float(self.f @ y)
        return total + sum(p * self.recourse(y, s) for s, p in enumerate(self.prob))

    def extensive_form(self) -> tuple[float, np.ndarray]:
        """Solve the monolithic deterministic equivalent by branch-and-bound."""
        n, k, s = len(self.f), len(self.q), self.scenarios
        m = len(self.h[0])
        cost = np.concatenate([self.f] + [p * self.q for p in self.prob])
        rows, rhs, senses = [], [], []
        for i in range(s):
            block = np.zeros((m, n + k * s))
            block[:, :n] = self.t[i]
            block[:, n + i * k: n + (i + 1) * k] = self.w
            rows.append(block)
            rhs.append(self.h[i])
            senses += [">="] * m
        for mat, vec, sense in ((self.g_mat, self.g_rhs, ">="), (np.eye(n), np.ones(n), "<=")):
            rows.append(np.hstack([mat, np.zeros((len(vec), k * s))]))
            rhs.append(vec)
            senses += [sense] * len(vec)
        res = solve_mip(cost, np.vstack(rows), np.concatenate(rhs), senses, range(n))
        return res.objective, res.x[:n]


@dataclass
class Cut:
    """``theta[group] >= const + slope @ y``; ``group = -1`` is a feasibility cut."""

    group: int
    const: float
    slope: np.ndarray


@dataclass
class BendersResult:
    """Outcome of a Benders run."""

    y: np.ndarray
    objective: float
    lower_bound: float
    iterations: int
    cuts: list[Cut]
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def feasibility_cuts(self) -> int:
        return sum(c.group < 0 for c in self.cuts)


def _subproblem(problem: TwoStageProblem, y: np.ndarray, s: int,
                core: np.ndarray | None) -> tuple[bool, float, np.ndarray]:
    """Return ``(feasible, value, multipliers)`` for one scenario.

    With a ``core`` point, the Magnanti-Wong auxiliary LP picks, among all dual
    solutions optimal at ``y``, the one that is strongest at the core point,
    which yields a Pareto-optimal cut.
    """
    rhs = problem.h[s] - problem.t[s] @ y
    res = solve_lp(problem.q, problem.w, rhs, ">=")
    if res.status == "infeasible":
        assert res.farkas is not None
        return False, np.inf, np.maximum(res.farkas, 0.0)
    pi = np.maximum(res.duals, 0.0)
    if core is not None:
        core_rhs = problem.h[s] - problem.t[s] @ core
        a = np.vstack([problem.w.T, rhs])
        b = np.concatenate([problem.q, [res.objective - 1e-9 * (1 + abs(res.objective))]])
        senses = ["<="] * len(problem.q) + [">="]
        strong = solve_lp(-core_rhs, a, b, senses)
        if strong.status == "optimal":
            pi = strong.x
    return True, res.objective, pi


def _solve_master(problem: TwoStageProblem, cuts: list[Cut], groups: int,
                  relaxed: bool) -> tuple[float, np.ndarray]:
    """Solve the master over ``(y, theta)``; ``theta >= 0`` is valid as ``q >= 0``."""
    n = len(problem.f)
    cost = np.concatenate([problem.f, np.ones(groups)])
    assert problem.g_mat is not None and problem.g_rhs is not None
    rows = [np.hstack([problem.g_mat, np.zeros((len(problem.g_rhs), groups))]),
            np.hstack([np.eye(n), np.zeros((n, groups))])]
    rhs = list(problem.g_rhs) + [1.0] * n
    senses = [">="] * len(problem.g_rhs) + ["<="] * n
    for cut in cuts:
        row = np.zeros(n + groups)
        row[:n] = -cut.slope
        if cut.group >= 0:
            row[n + cut.group] = 1.0
        rows.append(row[None, :])
        rhs.append(cut.const)
        senses.append(">=")
    a, b = np.vstack(rows), np.array(rhs)
    if relaxed:
        res = solve_lp(cost, a, b, senses)
    else:
        res = solve_mip(cost, a, b, senses, range(n))
    if res.status != "optimal":
        raise ValueError("problem is infeasible")
    return res.objective, res.x[:n]


def benders(
    problem: TwoStageProblem,
    multi_cut: bool = True,
    pareto: bool = False,
    warm_start: bool = False,
    tol: float = 1e-6,
    max_iter: int = 500,
) -> BendersResult:
    """Run classical Benders decomposition.

    Args:
        multi_cut: one epigraph variable per scenario instead of one aggregate.
        pareto: strengthen optimality cuts with the Magnanti-Wong method.
        warm_start: first generate cuts from LP relaxations of the master
            (McDaniel-Devine), which are cheap and valid for the integer master.
    """
    groups = problem.scenarios if multi_cut else 1
    n = len(problem.f)
    core = np.full(n, 0.5)
    cuts: list[Cut] = []
    best, best_y, lower = np.inf, np.zeros(n), -np.inf
    relaxed = warm_start
    history: list[tuple[float, float]] = []

    for iteration in range(1, max_iter + 1):
        lower, y = _solve_master(problem, cuts, groups, relaxed)
        if not relaxed:
            y = np.round(y)
        total, feasible = float(problem.f @ y), True
        const, slope = np.zeros(groups), np.zeros((groups, n))
        for s in range(problem.scenarios):
            ok, value, pi = _subproblem(problem, y, s, core if pareto else None)
            c0, c1 = float(pi @ problem.h[s]), -(pi @ problem.t[s])
            if not ok:
                feasible = False
                scale = max(1.0, float(np.abs(pi).max()))
                # 0 >= pi @ (h - T y), stored in the common cut form.
                cuts.append(Cut(-1, c0 / scale, c1 / scale))
                continue
            p = problem.prob[s]
            total += p * value
            g = s if multi_cut else 0
            const[g] += p * c0
            slope[g] += p * c1
        if feasible or multi_cut:
            for g in range(groups):
                if multi_cut and not np.any(slope[g]) and const[g] == 0.0:
                    continue
                cuts.append(Cut(g, float(const[g]), slope[g].copy()))
        if not relaxed and feasible and total < best:
            best, best_y = total, y.copy()
        history.append((lower, best))
        if relaxed:
            # Leave the relaxation once its own gap is small.
            if feasible and total - lower <= 1e-3 * max(1.0, abs(total)):
                relaxed = False
            elif iteration >= 25:
                relaxed = False
            core = 0.5 * core + 0.5 * y
        elif np.isfinite(best) and best - lower <= tol * max(1.0, abs(best)):
            return BendersResult(best_y, best, lower, iteration, cuts, history)
        else:
            core = 0.5 * core + 0.5 * y
    raise RuntimeError("Benders decomposition did not converge")


def facility_location_instance(
    facilities: int, customers: int, scenarios: int, seed: int = 0
) -> TwoStageProblem:
    """Random stochastic capacitated facility-location problem.

    ``y_i`` opens a facility; the recourse ships uncertain demand at a cost
    proportional to Euclidean distance.  Capacities are generated so that
    opening everything is always feasible, but too few sites are not.
    """
    rng = np.random.default_rng(seed)
    sites, clients = rng.random((facilities, 2)), rng.random((customers, 2))
    unit = 10.0 * np.linalg.norm(sites[:, None, :] - clients[None, :, :], axis=2) + 1.0
    base = rng.uniform(5.0, 15.0, customers)
    demands = [np.round(base * rng.uniform(0.6, 1.4, customers), 1) for _ in range(scenarios)]
    peak = max(d.sum() for d in demands)
    cap = np.round(rng.uniform(0.7, 1.3, facilities) * 2.2 * peak / facilities, 1)
    cap *= max(1.0, 1.2 * peak / cap.sum())
    fixed = np.round(rng.uniform(40.0, 90.0, facilities) + cap, 1)
    w = np.zeros((customers + facilities, facilities * customers))
    for i in range(facilities):
        for j in range(customers):
            w[j, i * customers + j] = 1.0
            w[customers + i, i * customers + j] = -1.0
    t = np.zeros((customers + facilities, facilities))
    t[customers:] = np.diag(cap)
    h = [np.concatenate([d, np.zeros(facilities)]) for d in demands]
    return TwoStageProblem(fixed, unit.ravel(), w, h, [t] * scenarios,
                           np.full(scenarios, 1.0 / scenarios))

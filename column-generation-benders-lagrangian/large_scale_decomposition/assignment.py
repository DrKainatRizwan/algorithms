"""Lagrangian relaxation and Dantzig-Wolfe reformulation of generalised assignment.

Each job goes to exactly one agent, and agent ``i`` can absorb at most
``capacity[i]`` units of resource.  Dualising the assignment constraints leaves
one knapsack per agent; Geoffrion's theorem says the best Lagrangian bound
equals the Dantzig-Wolfe master value, and the two solvers here show it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .knapsack import bounded_knapsack
from .mip import solve_mip
from .simplex import solve_lp


@dataclass
class GAPInstance:
    """Costs and integer weights of shape ``(agents, jobs)`` plus capacities."""

    cost: np.ndarray
    weight: np.ndarray
    capacity: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.cost.shape  # type: ignore[return-value]

    def value(self, agent_of: np.ndarray) -> float:
        """Cost of a complete assignment, or ``inf`` if it overloads an agent."""
        jobs = np.arange(self.shape[1])
        load = np.zeros(self.shape[0])
        np.add.at(load, agent_of, self.weight[agent_of, jobs])
        if np.any(load > self.capacity):
            return float("inf")
        return float(self.cost[agent_of, jobs].sum())

    def compact_form(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Matrices of the textbook integer program over ``x[i, j]``."""
        m, n = self.shape
        assign = np.kron(np.ones((1, m)), np.eye(n))
        load = np.zeros((m, m * n))
        for i in range(m):
            load[i, i * n:(i + 1) * n] = self.weight[i]
        a = np.vstack([assign, load, np.eye(m * n)])
        b = np.concatenate([np.ones(n), self.capacity, np.ones(m * n)])
        return self.cost.ravel().astype(float), a, b, ["="] * n + ["<="] * (m + m * n)

    def lp_bound(self) -> float:
        """Value of the LP relaxation of the compact formulation."""
        c, a, b, senses = self.compact_form()
        return solve_lp(c, a, b, senses).objective

    def exact(self) -> float:
        """Optimal value by branch-and-bound (small instances only)."""
        c, a, b, senses = self.compact_form()
        return solve_mip(c, a, b, senses, range(len(c))).objective


def random_instance(agents: int, jobs: int, seed: int = 0, tightness: float = 0.85) -> GAPInstance:
    """Instance with negatively correlated costs and weights (hard class C/D style)."""
    rng = np.random.default_rng(seed)
    weight = rng.integers(5, 26, size=(agents, jobs))
    cost = 40 - weight + rng.integers(0, 11, size=(agents, jobs))
    capacity = np.floor(tightness * weight.sum(axis=1) / agents).astype(int)
    return GAPInstance(cost.astype(float), weight, capacity)


def lagrangian_bound(inst: GAPInstance, u: np.ndarray) -> tuple[float, np.ndarray]:
    """Evaluate ``L(u)`` and return the relaxed (0/1) solution attaining it."""
    m, n = inst.shape
    x = np.zeros((m, n), dtype=int)
    total = float(u.sum())
    for i in range(m):
        value, x[i] = bounded_knapsack(u - inst.cost[i], inst.weight[i], int(inst.capacity[i]))
        total -= value
    return total, x


def repair(inst: GAPInstance, relaxed: np.ndarray) -> np.ndarray | None:
    """Turn a relaxed solution into a feasible assignment, if the greedy succeeds.

    Over-assigned jobs keep their cheapest chosen agent; unassigned jobs are
    inserted by maximum regret; finally single-job shifts are applied.
    """
    m, n = inst.shape
    agent_of = np.full(n, -1)
    load = np.zeros(m)
    for j in range(n):
        owners = np.flatnonzero(relaxed[:, j])
        if owners.size:
            i = int(owners[np.argmin(inst.cost[owners, j])])
            agent_of[j] = i
            load[i] += inst.weight[i, j]
    while np.any(agent_of < 0):
        best: tuple[float, int, int] | None = None
        for j in np.flatnonzero(agent_of < 0):
            fits = np.flatnonzero(load + inst.weight[:, j] <= inst.capacity)
            if fits.size == 0:
                return None
            order = fits[np.argsort(inst.cost[fits, j], kind="stable")]
            regret = (inst.cost[order[1], j] - inst.cost[order[0], j]
                      if order.size > 1 else np.inf)
            if best is None or regret > best[0]:
                best = (float(regret), int(j), int(order[0]))
        assert best is not None
        _, j, i = best
        agent_of[j] = i
        load[i] += inst.weight[i, j]
    improved = True
    while improved:
        improved = False
        for j in range(n):
            old = agent_of[j]
            for i in range(m):
                if (inst.cost[i, j] < inst.cost[old, j]
                        and load[i] + inst.weight[i, j] <= inst.capacity[i]):
                    load[old] -= inst.weight[old, j]
                    load[i] += inst.weight[i, j]
                    agent_of[j] = old = i
                    improved = True
    return agent_of


@dataclass
class DualResult:
    """Lower and upper bounds produced by a dual method."""

    lower_bound: float
    upper_bound: float
    multipliers: np.ndarray
    assignment: np.ndarray | None
    iterations: int
    history: list[float] = field(default_factory=list)


def subgradient(inst: GAPInstance, iterations: int = 300, theta: float = 2.0,
                patience: int = 15) -> DualResult:
    """Maximise ``L(u)`` by unconstrained subgradient ascent with Polyak steps.

    The step is ``theta * (UB - L(u)) / ||g||^2`` and ``theta`` is halved after
    ``patience`` iterations without improvement (Held, Wolfe and Crowder).
    """
    u = np.sort(inst.cost, axis=0)[min(1, inst.shape[0] - 1)].astype(float)
    best, best_u, stall = -np.inf, u.copy(), 0
    upper, incumbent = np.inf, None
    history: list[float] = []
    it = 0
    for it in range(1, iterations + 1):
        value, x = lagrangian_bound(inst, u)
        history.append(value)
        if value > best + 1e-9:
            best, best_u, stall = value, u.copy(), 0
        else:
            stall += 1
            if stall >= patience:
                theta, stall = theta / 2, 0
        candidate = repair(inst, x)
        if candidate is not None and inst.value(candidate) < upper:
            upper, incumbent = inst.value(candidate), candidate
        g = 1.0 - x.sum(axis=0)
        norm = float(g @ g)
        # Integer costs allow rounding the lower bound up.
        if norm == 0 or np.ceil(best - 1e-6) >= upper or theta < 1e-4:
            break
        target = upper if np.isfinite(upper) else value + 0.1 * abs(value) + 1.0
        u = u + theta * (target - value) / norm * g
    return DualResult(best, upper, best_u, incumbent, it, history)


def dantzig_wolfe(inst: GAPInstance, max_iter: int = 500) -> DualResult:
    """Column generation over agent schedules (Kelley's method on the dual).

    Artificial columns with a large cost keep the restricted master feasible.
    """
    m, n = inst.shape
    big = float(inst.cost.max(axis=0).sum()) + 1.0
    costs = [big] * n
    columns = [np.concatenate([np.eye(n)[j], np.zeros(m)]) for j in range(n)]
    seen: set[tuple[int, bytes]] = set()
    best, best_u = -np.inf, np.zeros(n)
    history: list[float] = []
    rhs = np.ones(n + m)
    senses = ["="] * n + ["<="] * m
    for it in range(1, max_iter + 1):
        master = solve_lp(costs, np.column_stack(columns), rhs, senses)
        u, mu = master.duals[:n], master.duals[n:]
        bound = float(u.sum())
        added = 0
        for i in range(m):
            value, x = bounded_knapsack(u - inst.cost[i], inst.weight[i], int(inst.capacity[i]))
            bound -= value
            key = (i, x.tobytes())
            if -value - mu[i] < -1e-7 and key not in seen:
                seen.add(key)
                costs.append(float(inst.cost[i] @ x))
                columns.append(np.concatenate([x, np.eye(m)[i]]))
                added += 1
        if bound > best:
            best, best_u = bound, u.copy()
        history.append(master.objective)
        if added == 0 or master.objective - best <= 1e-6:
            return DualResult(master.objective, np.inf, best_u, None, it, history)
    raise RuntimeError("Dantzig-Wolfe did not converge")

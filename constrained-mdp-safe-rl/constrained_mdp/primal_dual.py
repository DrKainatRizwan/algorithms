"""Iterative Lagrangian and primal methods for constrained MDPs.

Every solver uses exact policy evaluation, so differences between them are due
to the optimisation dynamics alone.  Each returns the final policy together
with a *mixture* policy obtained by averaging occupancy measures, which is the
object covered by average-iterate convergence guarantees.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mdp import (CMDP, deterministic_policy, evaluate, occupancy,
                  policy_from_occupancy, q_values, uniform_policy)
from .planning import policy_iteration


@dataclass
class Trace:
    """Per-iteration history of a solver."""

    rewards: list[float] = field(default_factory=list)
    costs: list[np.ndarray] = field(default_factory=list)
    multipliers: list[np.ndarray] = field(default_factory=list)
    dual_values: list[float] = field(default_factory=list)
    last_policy: np.ndarray | None = None
    average_policy: np.ndarray | None = None

    def record(self, reward: float, costs: np.ndarray, lam: np.ndarray) -> None:
        self.rewards.append(reward)
        self.costs.append(costs.copy())
        self.multipliers.append(lam.copy())

    def oscillation(self, window: int = 100) -> float:
        """Standard deviation of the first cost over the final iterations."""
        return float(np.std([c[0] for c in self.costs[-window:]]))


def _lagrangian(mdp: CMDP, lam: np.ndarray) -> np.ndarray:
    return mdp.reward - np.tensordot(lam, mdp.costs, axes=1)


def _mirror_step(policy: np.ndarray, direction: np.ndarray, eta: float) -> np.ndarray:
    """Multiplicative-weights (softmax natural gradient) policy update."""
    logits = np.log(np.maximum(policy, 1e-300)) + eta * direction
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def dual_subgradient(mdp: CMDP, iterations: int = 300, step: float = 2.0) -> Trace:
    """Projected subgradient descent on the dual function.

    Each iteration computes an exact best response to the current prices.  The
    recorded ``dual_values`` are all upper bounds on the constrained optimum.
    """
    trace = Trace()
    lam = np.zeros(mdp.n_constraints)
    total = np.zeros_like(mdp.reward)
    actions = None
    for t in range(1, iterations + 1):
        actions, value = policy_iteration(mdp, _lagrangian(mdp, lam), actions)
        policy = deterministic_policy(actions, mdp.n_actions)
        measure = occupancy(mdp, policy)
        total += measure
        costs = np.sum(mdp.costs * measure, axis=(1, 2))
        trace.dual_values.append(value + float(lam @ mdp.budgets))
        trace.record(float(np.sum(measure * mdp.reward)), costs, lam)
        lam = np.maximum(0.0, lam + step / np.sqrt(t) * (costs - mdp.budgets))
    trace.last_policy = policy
    trace.average_policy = policy_from_occupancy(total / iterations)
    return trace


def natural_policy_gradient(
    mdp: CMDP,
    iterations: int = 500,
    policy_step: float = 1.0,
    dual_step: float = 1.0,
    lambda_max: float = 20.0,
    optimistic: bool = False,
) -> Trace:
    """NPG primal-dual (Ding et al., 2020), optionally with optimism.

    With ``optimistic=True`` both players extrapolate their gradients
    (``2 g_t - g_{t-1}``), which damps the rotation of the saddle-point
    dynamics and improves last-iterate behaviour.
    """
    trace = Trace()
    policy = uniform_policy(mdp)
    lam = np.zeros(mdp.n_constraints)
    total = np.zeros_like(mdp.reward)
    old_q, old_gap = None, None
    for _ in range(iterations):
        measure = occupancy(mdp, policy)
        total += measure
        costs = np.sum(mdp.costs * measure, axis=(1, 2))
        trace.record(float(np.sum(measure * mdp.reward)), costs, lam)
        q = q_values(mdp, policy, _lagrangian(mdp, lam))
        gap = costs - mdp.budgets
        q_used, gap_used = q, gap
        if optimistic and old_q is not None:
            q_used, gap_used = 2 * q - old_q, 2 * gap - old_gap
        old_q, old_gap = q, gap
        trace.last_policy = policy
        policy = _mirror_step(policy, q_used, policy_step)
        lam = np.clip(lam + dual_step * gap_used, 0.0, lambda_max)
    trace.average_policy = policy_from_occupancy(total / iterations)
    return trace


def pid_lagrangian(
    mdp: CMDP,
    iterations: int = 500,
    policy_step: float = 1.0,
    kp: float = 5.0,
    ki: float = 0.5,
    kd: float = 5.0,
) -> Trace:
    """PID-controlled multipliers (Stooke, Achiam and Abbeel, 2020).

    ``kp = kd = 0`` gives ordinary integral (gradient) ascent on the prices.
    """
    trace = Trace()
    policy = uniform_policy(mdp)
    integral = np.zeros(mdp.n_constraints)
    previous = None
    total = np.zeros_like(mdp.reward)
    for _ in range(iterations):
        measure = occupancy(mdp, policy)
        total += measure
        costs = np.sum(mdp.costs * measure, axis=(1, 2))
        gap = costs - mdp.budgets
        integral = np.maximum(0.0, integral + ki * gap)
        rise = 0.0 if previous is None else np.maximum(0.0, costs - previous)
        previous = costs
        lam = np.maximum(0.0, kp * gap + integral + kd * rise)
        trace.record(float(np.sum(measure * mdp.reward)), costs, lam)
        trace.last_policy = policy
        # Rescaling by 1 + |lambda| keeps the effective step size bounded.
        q = q_values(mdp, policy, _lagrangian(mdp, lam)) / (1.0 + lam.sum())
        policy = _mirror_step(policy, q, policy_step)
    trace.average_policy = policy_from_occupancy(total / iterations)
    return trace


def crpo(
    mdp: CMDP, iterations: int = 500, policy_step: float = 0.5, tolerance: float = 2e-3
) -> Trace:
    """Constraint-rectified policy optimisation (Xu, Liang and Lan, 2021).

    No multipliers: improve the reward while all constraints hold within
    ``tolerance``, otherwise reduce the most violated cost.  The mixture
    averages only the reward-improving iterates.
    """
    trace = Trace()
    policy = uniform_policy(mdp)
    total = np.zeros_like(mdp.reward)
    accepted = 0
    for _ in range(iterations):
        measure = occupancy(mdp, policy)
        costs = np.sum(mdp.costs * measure, axis=(1, 2))
        trace.record(float(np.sum(measure * mdp.reward)), costs, np.zeros(mdp.n_constraints))
        trace.last_policy = policy
        excess = costs - mdp.budgets
        worst = int(np.argmax(excess))
        if excess[worst] <= tolerance:
            total += measure
            accepted += 1
            signal = mdp.reward
        else:
            signal = -mdp.costs[worst]
        policy = _mirror_step(policy, q_values(mdp, policy, signal), policy_step)
    trace.average_policy = (
        policy_from_occupancy(total / accepted) if accepted else trace.last_policy
    )
    return trace


def summarise(mdp: CMDP, trace: Trace, optimum: float) -> dict[str, float]:
    """Optimality gap and worst violation of the mixture and last iterates."""
    report: dict[str, float] = {}
    for name, policy in (("mix", trace.average_policy), ("last", trace.last_policy)):
        reward, costs = evaluate(mdp, policy)
        report[f"{name}_gap"] = optimum - reward
        report[f"{name}_violation"] = float(max(0.0, np.max(costs - mdp.budgets)))
    return report

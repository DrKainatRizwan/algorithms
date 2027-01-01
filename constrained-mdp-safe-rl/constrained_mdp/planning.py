"""Exact planning: occupancy-measure linear programming and policy iteration."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .mdp import (CMDP, deterministic_policy, evaluate, policy_from_occupancy,
                  q_values, violation)
from .simplex import solve_standard_form


@dataclass
class LPSolution:
    """Optimal solution of a CMDP.

    ``multipliers`` are the shadow prices of the budgets and ``values`` the
    dual value function, with
    ``reward = (1 - gamma) * start @ values + multipliers @ budgets``.
    """

    feasible: bool
    reward: float
    cost_values: np.ndarray
    occupancy: np.ndarray
    policy: np.ndarray
    multipliers: np.ndarray
    values: np.ndarray


def flow_matrix(mdp: CMDP) -> tuple[np.ndarray, np.ndarray]:
    """Bellman flow constraints ``E d = (1 - gamma) start`` on occupancies."""
    S, A = mdp.n_states, mdp.n_actions
    outflow = np.repeat(np.eye(S), A, axis=1)
    inflow = mdp.transitions.reshape(S * A, S).T
    return outflow - mdp.gamma * inflow, (1.0 - mdp.gamma) * mdp.start


def solve_lp(mdp: CMDP) -> LPSolution:
    """Solve the CMDP exactly through its occupancy-measure linear program."""
    S, A, K = mdp.n_states, mdp.n_actions, mdp.n_constraints
    flow, rhs = flow_matrix(mdp)
    matrix = np.zeros((S + K, S * A + K))
    matrix[:S, :S * A] = flow
    matrix[S:, :S * A] = mdp.costs.reshape(K, S * A)
    matrix[S:, S * A:] = np.eye(K)
    objective = np.concatenate([-mdp.reward.ravel(), np.zeros(K)])
    result = solve_standard_form(objective, matrix, np.concatenate([rhs, mdp.budgets]))
    if result.status != "optimal":
        empty = np.zeros((S, A))
        return LPSolution(False, np.nan, np.full(K, np.nan), empty,
                          policy_from_occupancy(empty), np.zeros(K), np.zeros(S))
    measure = result.x[:S * A].reshape(S, A)
    return LPSolution(
        True,
        float(np.sum(measure * mdp.reward)),
        np.sum(mdp.costs * measure, axis=(1, 2)),
        measure,
        policy_from_occupancy(measure),
        np.maximum(-result.duals[S:], 0.0),
        -result.duals[:S],
    )


def policy_iteration(
    mdp: CMDP, signal: np.ndarray, initial: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Optimal deterministic actions and normalised value for ``signal``."""
    actions = np.zeros(mdp.n_states, dtype=int) if initial is None else initial.copy()
    states = np.arange(mdp.n_states)
    while True:
        q = q_values(mdp, deterministic_policy(actions, mdp.n_actions), signal)
        greedy = np.argmax(q, axis=1)
        improved = q[states, greedy] > q[states, actions] + 1e-10
        if not improved.any():
            value = (1.0 - mdp.gamma) * float(mdp.start @ q[states, actions])
            return actions, value
        actions = np.where(improved, greedy, actions)


def randomised_states(policy: np.ndarray, measure: np.ndarray, tol: float = 1e-7) -> int:
    """Number of visited states in which the policy mixes actions.

    A basic optimal solution randomises in at most ``K`` states.
    """
    visited = measure.sum(axis=1) > tol
    return int(np.sum(visited & ((policy > tol).sum(axis=1) > 1)))


def best_deterministic(mdp: CMDP, limit: int = 200_000) -> tuple[np.ndarray | None, float]:
    """Exhaustive search for the best feasible deterministic policy.

    Finding it is NP-hard in general; this is a reference for tiny instances.
    """
    if mdp.n_actions ** mdp.n_states > limit:
        raise ValueError("instance too large for enumeration")
    best_actions, best_value = None, -np.inf
    for choice in product(range(mdp.n_actions), repeat=mdp.n_states):
        actions = np.array(choice)
        reward, costs = evaluate(mdp, deterministic_policy(actions, mdp.n_actions))
        if violation(mdp, costs) <= 1e-10 and reward > best_value:
            best_actions, best_value = actions, reward
    return best_actions, float(best_value)


def budget_frontier(
    mdp: CMDP, budgets: np.ndarray, constraint: int = 0
) -> list[tuple[float, float, float]]:
    """Sweep one budget; returns ``(budget, optimal reward, shadow price)``.

    The optimal reward is concave, non-decreasing and piecewise linear in the
    budget.  Infeasible budgets yield ``nan`` rewards.
    """
    curve = []
    for value in budgets:
        changed = mdp.budgets.copy()
        changed[constraint] = value
        solution = solve_lp(mdp.with_budgets(changed))
        price = float(solution.multipliers[constraint]) if solution.feasible else np.nan
        curve.append((float(value), solution.reward, price))
    return curve

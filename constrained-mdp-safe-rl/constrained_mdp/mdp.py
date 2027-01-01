"""Finite constrained Markov decision processes and exact policy evaluation.

All values are *normalised*: ``J(pi) = (1 - gamma) * E[sum_t gamma^t r_t]``.
A value is therefore a discounted per-step average, lives on the same scale as
the one-step signal, and equals the inner product of the signal with the
discounted occupancy measure of the policy.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# Grid actions: up, right, down, left, stay.
MOVES: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1), (0, 0))
STAY = 4


@dataclass(frozen=True)
class CMDP:
    """A finite CMDP: maximise reward subject to ``J_k(pi) <= budgets[k]``.

    Attributes:
        transitions: array ``(S, A, S)`` of next-state probabilities.
        reward: array ``(S, A)``.
        costs: array ``(K, S, A)``, one table per constraint.
        budgets: array ``(K,)`` of upper bounds on normalised cost values.
        start: initial state distribution ``(S,)``.
        gamma: discount factor in ``[0, 1)``.
    """

    transitions: np.ndarray
    reward: np.ndarray
    costs: np.ndarray
    budgets: np.ndarray
    start: np.ndarray
    gamma: float

    def __post_init__(self) -> None:
        S, A = self.reward.shape
        if self.transitions.shape != (S, A, S):
            raise ValueError("transitions must have shape (S, A, S)")
        if self.costs.ndim != 3 or self.costs.shape[1:] != (S, A):
            raise ValueError("costs must have shape (K, S, A)")
        if self.budgets.shape != (self.costs.shape[0],):
            raise ValueError("budgets must have one entry per cost table")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must lie in [0, 1)")
        if np.any(self.transitions < -1e-12) or not np.allclose(self.transitions.sum(axis=2), 1.0):
            raise ValueError("transition rows must be probability distributions")
        if self.start.shape != (S,) or not np.isclose(self.start.sum(), 1.0):
            raise ValueError("start must be a distribution over states")

    @property
    def n_states(self) -> int:
        return self.reward.shape[0]

    @property
    def n_actions(self) -> int:
        return self.reward.shape[1]

    @property
    def n_constraints(self) -> int:
        return self.costs.shape[0]

    def with_budgets(self, budgets: np.ndarray | list[float]) -> "CMDP":
        """Return a copy with different constraint budgets."""
        return replace(self, budgets=np.asarray(budgets, dtype=float))


def uniform_policy(mdp: CMDP) -> np.ndarray:
    """The policy choosing every action with equal probability."""
    return np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)


def deterministic_policy(actions: np.ndarray, n_actions: int) -> np.ndarray:
    """One-hot policy table from an array of actions."""
    return np.eye(n_actions)[np.asarray(actions, dtype=int)]


def policy_transition(mdp: CMDP, policy: np.ndarray) -> np.ndarray:
    """State-to-state transition matrix induced by ``policy``."""
    return np.einsum("sa,sat->st", policy, mdp.transitions)


def state_values(mdp: CMDP, policy: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """Unnormalised value function ``V = (I - gamma P_pi)^-1 r_pi``."""
    system = np.eye(mdp.n_states) - mdp.gamma * policy_transition(mdp, policy)
    return np.linalg.solve(system, np.sum(policy * signal, axis=1))


def q_values(mdp: CMDP, policy: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """Unnormalised state-action values of ``policy`` for a signal table."""
    return signal + mdp.gamma * mdp.transitions @ state_values(mdp, policy, signal)


def occupancy(mdp: CMDP, policy: np.ndarray) -> np.ndarray:
    """Normalised discounted state-action occupancy measure ``(S, A)``."""
    system = np.eye(mdp.n_states) - mdp.gamma * policy_transition(mdp, policy).T
    states = np.linalg.solve(system, (1.0 - mdp.gamma) * mdp.start)
    return states[:, None] * policy


def policy_from_occupancy(measure: np.ndarray) -> np.ndarray:
    """Recover ``pi(a|s)``; states with no mass get the uniform distribution."""
    measure = np.clip(measure, 0.0, None)
    mass = measure.sum(axis=1, keepdims=True)
    uniform = np.full_like(measure, 1.0 / measure.shape[1])
    return np.where(mass > 1e-12, measure / np.maximum(mass, 1e-300), uniform)


def evaluate(mdp: CMDP, policy: np.ndarray) -> tuple[float, np.ndarray]:
    """Return ``(reward value, cost values)`` of a stationary policy."""
    measure = occupancy(mdp, policy)
    return float(np.sum(measure * mdp.reward)), np.sum(mdp.costs * measure, axis=(1, 2))


def violation(mdp: CMDP, cost_values: np.ndarray) -> float:
    """Largest amount by which any budget is exceeded (zero if feasible)."""
    return float(max(0.0, np.max(cost_values - mdp.budgets, initial=0.0)))


def hazard_grid(
    rows: int = 5,
    cols: int = 6,
    slip: float = 0.1,
    gamma: float = 0.95,
    hazard_budget: float = 0.02,
    move_budget: float | None = None,
) -> CMDP:
    """Navigation task with a hazardous strip between the start and the goal.

    The agent starts bottom-left and collects reward 1 per step while at the
    bottom-right goal.  The cells between them are hazards (cost 1 per visit),
    so the short route is dangerous and the safe route goes around.  With
    probability ``slip`` a uniformly random action replaces the chosen one.
    ``move_budget`` adds a second constraint on the frequency of moving.
    """
    if rows < 2 or cols < 3:
        raise ValueError("grid must be at least 2 x 3")
    S, A = rows * cols, len(MOVES)
    moves = np.zeros((S, A, S))
    for s in range(S):
        r, c = divmod(s, cols)
        for a, (dr, dc) in enumerate(MOVES):
            nr, nc = min(max(r + dr, 0), rows - 1), min(max(c + dc, 0), cols - 1)
            moves[s, a, nr * cols + nc] = 1.0
    transitions = (1.0 - slip) * moves + slip * moves.mean(axis=1, keepdims=True)
    start_state, goal = (rows - 1) * cols, rows * cols - 1
    reward = np.zeros((S, A))
    reward[goal] = 1.0
    hazard = np.zeros((S, A))
    hazard[start_state + 1:goal] = 1.0
    costs, budgets = [hazard], [hazard_budget]
    if move_budget is not None:
        moving = np.ones((S, A))
        moving[:, STAY] = 0.0
        costs.append(moving)
        budgets.append(move_budget)
    start = np.zeros(S)
    start[start_state] = 1.0
    return CMDP(transitions, reward, np.array(costs), np.array(budgets), start, gamma)


def garnet(
    n_states: int,
    n_actions: int,
    branching: int,
    n_constraints: int = 1,
    gamma: float = 0.9,
    tightness: float = 0.7,
    seed: int = 0,
) -> CMDP:
    """Random sparse CMDP (Garnet) that is guaranteed to be feasible.

    Budgets are ``tightness`` times the cost of the uniform policy, raised if
    necessary to the cost of one fixed reference policy that minimises the sum
    of immediate costs, so that at least that policy is admissible.
    """
    if not 1 <= branching <= n_states:
        raise ValueError("branching must lie in [1, n_states]")
    rng = np.random.default_rng(seed)
    transitions = np.zeros((n_states, n_actions, n_states))
    for s in range(n_states):
        for a in range(n_actions):
            successors = rng.choice(n_states, size=branching, replace=False)
            transitions[s, a, successors] = rng.dirichlet(np.ones(branching))
    reward = rng.random((n_states, n_actions))
    # Costs correlate with reward so that the constraints actually bind.
    costs = 0.6 * reward + 0.4 * rng.random((n_constraints, n_states, n_actions))
    start = np.full(n_states, 1.0 / n_states)
    mdp = CMDP(transitions, reward, costs, np.zeros(n_constraints), start, gamma)
    _, uniform_cost = evaluate(mdp, uniform_policy(mdp))
    cheap = deterministic_policy(np.argmin(costs.sum(axis=0), axis=1), n_actions)
    _, cheap_cost = evaluate(mdp, cheap)
    return mdp.with_budgets(np.maximum(tightness * uniform_cost, cheap_cost + 1e-3))

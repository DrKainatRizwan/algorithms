"""Learning an unknown CMDP from interaction.

Reward and cost tables are known; the transition kernel is not.  Two
model-based agents re-plan with the occupancy linear program after every
batch of experience:

* ``optimistic``: rewards are inflated and costs deflated by a count-based
  bonus (in the spirit of OptCMDP, Efroni et al., 2020).  Learns quickly but
  may break the budgets while learning.
* ``pessimistic``: rewards are inflated but costs are *also* inflated, and a
  known strictly safe baseline policy is executed whenever the pessimistic
  program is infeasible (in the spirit of OptPess-LP, Liu et al., 2021).

The bonus is a practical, scaled-down ``beta / sqrt(N)`` rather than the
theoretical confidence width, so pessimistic safety is empirical.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .mdp import CMDP, evaluate, uniform_policy, violation
from .planning import solve_lp


class EmpiricalModel:
    """Transition counts and the maximum-likelihood kernel."""

    def __init__(self, n_states: int, n_actions: int) -> None:
        self.counts = np.zeros((n_states, n_actions, n_states))

    def update(self, state: int, action: int, successor: int) -> None:
        self.counts[state, action, successor] += 1

    @property
    def visits(self) -> np.ndarray:
        return self.counts.sum(axis=2)

    def transitions(self) -> np.ndarray:
        """Empirical kernel; unvisited pairs are assumed to self-loop."""
        visits = self.visits[:, :, None]
        S = self.counts.shape[0]
        loops = np.broadcast_to(np.eye(S)[:, None, :], self.counts.shape)
        return np.where(visits > 0, self.counts / np.maximum(visits, 1), loops)


def sample_steps(
    mdp: CMDP, policy: np.ndarray, model: EmpiricalModel, steps: int,
    rng: np.random.Generator,
) -> None:
    """Follow ``policy``, restarting from ``start`` with probability 1 - gamma."""
    action_cdf = np.cumsum(policy, axis=1)
    next_cdf = np.cumsum(mdp.transitions, axis=2)
    start_cdf = np.cumsum(mdp.start)
    draws = rng.random((steps, 3))
    top_s, top_a = mdp.n_states - 1, mdp.n_actions - 1
    state = min(int(np.searchsorted(start_cdf, rng.random(), "right")), top_s)
    for u_action, u_next, u_reset in draws:
        action = min(int(np.searchsorted(action_cdf[state], u_action, "right")), top_a)
        successor = min(int(np.searchsorted(next_cdf[state, action], u_next, "right")), top_s)
        model.update(state, action, successor)
        if u_reset < mdp.gamma:
            state = successor
        else:
            # The reset draw, rescaled to [0, 1), selects the new start state.
            fresh = (u_reset - mdp.gamma) / (1.0 - mdp.gamma)
            state = min(int(np.searchsorted(start_cdf, fresh, "right")), top_s)


def safe_baseline(mdp: CMDP, fraction: float = 0.5, noise: float = 0.05) -> np.ndarray:
    """A conservative, exploratory policy that is strictly feasible.

    Built from the true model, it stands in for the prior knowledge (a human
    controller, say) that safe exploration requires.
    """
    cautious = solve_lp(mdp.with_budgets(fraction * mdp.budgets))
    if not cautious.feasible:
        raise ValueError("no policy satisfies the tightened budgets")
    epsilon = noise
    for _ in range(30):
        policy = (1 - epsilon) * cautious.policy + epsilon * uniform_policy(mdp)
        if violation(mdp, evaluate(mdp, policy)[1]) == 0.0:
            return policy
        epsilon /= 2
    return cautious.policy


@dataclass
class LearningCurve:
    """True performance of the policy deployed in every episode."""

    rewards: list[float] = field(default_factory=list)
    violations: list[float] = field(default_factory=list)
    fallbacks: int = 0
    policy: np.ndarray | None = None

    @property
    def cumulative_violation(self) -> float:
        return float(np.sum(self.violations))

    def regret(self, optimum: float) -> float:
        """Sum of positive reward shortfalls relative to the constrained optimum."""
        return float(np.sum(np.maximum(optimum - np.array(self.rewards), 0.0)))


def learn(
    mdp: CMDP,
    mode: str = "optimistic",
    episodes: int = 40,
    steps_per_episode: int = 500,
    beta: float = 0.1,
    baseline: np.ndarray | None = None,
    seed: int = 0,
) -> LearningCurve:
    """Run a model-based learner and record the true value of each policy."""
    if mode not in ("optimistic", "pessimistic"):
        raise ValueError("mode must be 'optimistic' or 'pessimistic'")
    if mode == "pessimistic" and baseline is None:
        raise ValueError("pessimistic learning needs a safe baseline policy")
    rng = np.random.default_rng(seed)
    model = EmpiricalModel(mdp.n_states, mdp.n_actions)
    curve = LearningCurve()
    sign = -1.0 if mode == "optimistic" else 1.0
    for _ in range(episodes):
        bonus = beta / np.sqrt(np.maximum(model.visits, 1.0))
        planning = replace(
            mdp,
            transitions=model.transitions(),
            reward=mdp.reward + bonus,
            costs=mdp.costs + sign * bonus[None],
        )
        solution = solve_lp(planning)
        if solution.feasible:
            policy = solution.policy
        else:
            curve.fallbacks += 1
            policy = baseline if baseline is not None else uniform_policy(mdp)
        reward, costs = evaluate(mdp, policy)
        curve.rewards.append(reward)
        curve.violations.append(violation(mdp, costs))
        curve.policy = policy
        sample_steps(mdp, policy, model, steps_per_episode, rng)
    return curve

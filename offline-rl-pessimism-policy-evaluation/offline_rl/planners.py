"""Policy learning from a fixed dataset.

All planners return a :class:`PlanResult`.  They differ only in how they treat
state-action pairs that the data says little about.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset, EmpiricalModel, softmax_policy
from .mdp import one_hot


@dataclass
class PlanResult:
    """A learned policy, its action-value estimate and the sweeps used."""

    policy: np.ndarray
    q: np.ndarray
    iterations: int


def behaviour_cloning(data: Dataset) -> PlanResult:
    """Imitate the logged action frequencies."""
    model = EmpiricalModel.fit(data)
    return PlanResult(model.behaviour(), np.zeros_like(model.counts), 0)


def certainty_equivalence(
    data: Dataset, gamma: float, tol: float = 1e-8, max_iter: int = 5000
) -> PlanResult:
    """Value iteration on the maximum-likelihood model, trusting it completely.

    Unobserved pairs keep the estimate of a zero-reward self-loop.
    """
    model = EmpiricalModel.fit(data)
    q = np.zeros_like(model.counts)
    for it in range(1, max_iter + 1):
        new_q = model.reward + gamma * model.transition @ q.max(axis=1)
        delta = np.max(np.abs(new_q - q))
        q = new_q
        if delta < tol:
            break
    return PlanResult(one_hot(q.argmax(axis=1), data.n_actions), q, it)


def penalty_bonus(
    model: EmpiricalModel,
    v: np.ndarray,
    gamma: float,
    r_range: tuple[float, float],
    kind: str,
    scale: float,
    delta: float,
) -> np.ndarray:
    """Uncertainty penalty ``b(s, a)`` for the Bellman backup.

    ``hoeffding`` and ``bernstein`` are the usual practical penalties.
    ``weissman`` uses Hoeffding for the reward and the L1 deviation inequality
    for the transition vector, so it holds simultaneously for every value
    function.  It assumes rewards lie in ``r_range`` and treats visit counts as
    fixed; a union over possible counts would be needed to drop that assumption.
    """
    n = np.maximum(model.counts, 1.0)
    n_states, n_actions = model.counts.shape
    r_span = r_range[1] - r_range[0]
    v_span = r_span / (1.0 - gamma)
    if kind == "hoeffding":
        log_term = np.log(2 * n_states * n_actions / delta)
        return scale * v_span * np.sqrt(log_term / (2 * n))
    if kind == "bernstein":
        log_term = np.log(2 * n_states * n_actions / delta)
        mean = model.transition @ v
        variance = np.maximum(model.transition @ (v**2) - mean**2, 0.0)
        return scale * (np.sqrt(2 * variance * log_term / n) + v_span * log_term / (3 * n))
    if kind == "weissman":
        # Split delta between the reward and transition events.
        reward_log = np.log(4 * n_states * n_actions / delta)
        l1_log = n_states * np.log(2.0) + np.log(2 * n_states * n_actions / delta)
        reward_term = r_span * np.sqrt(reward_log / (2 * n))
        transition_term = gamma * v_span * 0.5 * np.sqrt(2 * l1_log / n)
        return scale * (reward_term + transition_term)
    raise ValueError(f"unknown penalty kind: {kind}")


def pessimistic_value_iteration(
    data: Dataset,
    gamma: float,
    r_range: tuple[float, float],
    kind: str = "bernstein",
    scale: float = 1.0,
    delta: float = 0.1,
    tol: float = 1e-8,
    max_iter: int = 5000,
) -> PlanResult:
    """Value iteration with a lower-confidence-bound penalty (VI-LCB).

    Iterates are forced to be non-decreasing, starting from the worst possible
    value, which keeps the data-dependent Bernstein penalty convergent.  The
    returned policy attains the running maximum, so under a valid penalty
    ``max_a q(s, a)`` lower-bounds the true value of that policy.
    """
    model = EmpiricalModel.fit(data)
    v_min = r_range[0] / (1.0 - gamma)
    v_max = r_range[1] / (1.0 - gamma)
    v = np.full(data.n_states, v_min)
    actions = model.counts.argmax(axis=1)
    q = np.full_like(model.counts, v_min)
    for it in range(1, max_iter + 1):
        bonus = penalty_bonus(model, v, gamma, r_range, kind, scale, delta)
        q = model.reward - bonus + gamma * model.transition @ v
        q = np.where(model.counts > 0, np.clip(q, v_min, v_max), v_min)
        best = q.max(axis=1)
        improved = best > v + 1e-12
        actions = np.where(improved, q.argmax(axis=1), actions)
        new_v = np.where(improved, best, v)
        change = np.max(new_v - v)
        v = new_v
        if change < tol:
            break
    return PlanResult(one_hot(actions, data.n_actions), q, it)


def spibb(
    data: Dataset,
    gamma: float,
    n_min: int,
    behaviour: np.ndarray | None = None,
    max_iter: int = 100,
) -> PlanResult:
    """Safe Policy Improvement with Baseline Bootstrapping (Pi_b-SPIBB).

    Pairs observed fewer than ``n_min`` times keep their baseline probability;
    only the remaining mass may move to the best well-supported action.
    """
    model = EmpiricalModel.fit(data)
    baseline = model.behaviour() if behaviour is None else behaviour
    free = model.counts >= n_min
    policy = baseline.copy()
    q = np.zeros_like(model.counts)
    states = np.arange(data.n_states)
    for it in range(1, max_iter + 1):
        p_pi = np.einsum("sa,san->sn", policy, model.transition)
        r_pi = np.sum(policy * model.reward, axis=1)
        v = np.linalg.solve(np.eye(data.n_states) - gamma * p_pi, r_pi)
        q = model.reward + gamma * model.transition @ v
        new_policy = np.where(free, 0.0, baseline)
        best = np.where(free, q, -np.inf).argmax(axis=1)
        mass = np.where(free, baseline, 0.0).sum(axis=1)
        has_free = free.any(axis=1)
        new_policy[states[has_free], best[has_free]] += mass[has_free]
        # Stop on value stagnation as well, so that ties cannot cycle.
        stable = np.allclose(np.sum(new_policy * q, axis=1), v, atol=1e-10)
        policy = new_policy
        if stable:
            break
    return PlanResult(policy, q, it)


def bcq(
    data: Dataset,
    gamma: float,
    threshold: float = 0.3,
    tol: float = 1e-8,
    max_iter: int = 5000,
) -> PlanResult:
    """Discrete batch-constrained Q-learning.

    Only actions whose estimated behaviour probability is at least ``threshold``
    times that of the most common action may be used in the backup.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    model = EmpiricalModel.fit(data)
    pi_b = model.behaviour()
    allowed = pi_b >= threshold * pi_b.max(axis=1, keepdims=True)
    allowed &= (model.counts > 0) | (model.counts.sum(axis=1, keepdims=True) == 0)
    q = np.zeros_like(model.counts)
    for it in range(1, max_iter + 1):
        v = np.where(allowed, q, -np.inf).max(axis=1)
        new_q = model.reward + gamma * model.transition @ v
        change = np.max(np.abs(new_q - q))
        q = new_q
        if change < tol:
            break
    actions = np.where(allowed, q, -np.inf).argmax(axis=1)
    return PlanResult(one_hot(actions, data.n_actions), q, it)


def conservative_q_learning(
    data: Dataset,
    gamma: float,
    r_range: tuple[float, float],
    alpha: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 3000,
) -> PlanResult:
    """Tabular CQL(H) with an exact soft-policy actor.

    Per visited state, descends on
    ``alpha * (logsumexp Q - E_data Q) + 0.5 * E_data (Q - TQ)^2``
    where the semi-gradient target uses ``V(s) = sum_a pi_Q(a|s) Q(s, a)`` and
    ``pi_Q = softmax(Q)``.  At a fixed point this ``V`` underestimates the value
    of ``pi_Q`` in the empirical model.  (A hard-max target does not have this
    property and can inflate values when ``alpha`` is large.)  Actions absent
    from the data receive only the downward push.  The returned policy is
    greedy over observed actions.
    """
    model = EmpiricalModel.fit(data)
    pi_b = model.behaviour()
    seen = model.counts.sum(axis=1) > 0
    v_min = r_range[0] / (1.0 - gamma)
    v_max = r_range[1] / (1.0 - gamma)
    q = np.zeros_like(model.counts)
    step = 1.0 / (1.0 + alpha)
    for it in range(1, max_iter + 1):
        soft = softmax_policy(q, 1.0)
        target = model.reward + gamma * model.transition @ np.sum(soft * q, axis=1)
        unseen = model.counts == 0
        grad = alpha * (soft - pi_b) + pi_b * (q - target)
        # Precondition by the data weight so rare actions converge quickly.
        new_q = q - step * grad / np.maximum(pi_b + alpha * soft, 1e-3)
        new_q = np.where(unseen & seen[:, None], q - step * (soft > 1e-8), new_q)
        new_q = np.where(seen[:, None], np.clip(new_q, v_min, v_max), 0.0)
        change = np.max(np.abs(new_q - q))
        q = new_q
        if change < tol:
            break
    actions = np.where(model.counts > 0, q, -np.inf).argmax(axis=1)
    return PlanResult(one_hot(actions, data.n_actions), q, it)

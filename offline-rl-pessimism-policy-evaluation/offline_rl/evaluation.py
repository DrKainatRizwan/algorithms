"""Off-policy evaluation: estimate a target policy's return from logged data.

Every estimator targets the ``horizon``-step discounted return, where the
horizon is the length of the logged trajectories.
"""

from __future__ import annotations

import numpy as np

from .data import Dataset, EmpiricalModel


def importance_ratios(data: Dataset, target: np.ndarray) -> np.ndarray:
    """Per-step ratios ``pi(a|s) / mu(a|s)`` as an ``(episodes, horizon)`` array."""
    return target[data.states, data.actions] / data.behaviour_probs


def _discounts(horizon: int, gamma: float) -> np.ndarray:
    return gamma ** np.arange(horizon)


def _normalise(weights: np.ndarray, weighted: bool) -> np.ndarray:
    """Turn raw cumulative weights into per-episode averaging weights."""
    if not weighted:
        return weights / weights.shape[0]
    totals = weights.sum(axis=0, keepdims=True)
    return weights / np.where(totals > 0, totals, 1.0)


def trajectory_returns(data: Dataset, target: np.ndarray, gamma: float) -> np.ndarray:
    """Per-episode importance-weighted returns (ordinary IS terms)."""
    weight = np.prod(importance_ratios(data, target), axis=1)
    return weight * (data.rewards @ _discounts(data.horizon, gamma))


def per_decision_returns(data: Dataset, target: np.ndarray, gamma: float) -> np.ndarray:
    """Per-episode per-decision IS terms; each reward uses only past ratios."""
    cumulative = np.cumprod(importance_ratios(data, target), axis=1)
    return (cumulative * data.rewards) @ _discounts(data.horizon, gamma)


def importance_sampling(
    data: Dataset, target: np.ndarray, gamma: float, weighted: bool = False
) -> float:
    """Trajectory-wise IS; ``weighted=True`` gives the self-normalised form."""
    weight = np.prod(importance_ratios(data, target), axis=1)
    returns = data.rewards @ _discounts(data.horizon, gamma)
    return float(_normalise(weight, weighted) @ returns)


def per_decision_importance_sampling(
    data: Dataset, target: np.ndarray, gamma: float, weighted: bool = False
) -> float:
    """Per-decision IS (optionally self-normalised at every time step)."""
    cumulative = np.cumprod(importance_ratios(data, target), axis=1)
    weights = _normalise(cumulative, weighted)
    return float(np.sum(weights * data.rewards * _discounts(data.horizon, gamma)))


def finite_horizon_q(
    model: EmpiricalModel, target: np.ndarray, gamma: float, horizon: int
) -> np.ndarray:
    """``Q_t`` of the target in the fitted model, shape ``(horizon + 1, S, A)``."""
    q = np.zeros((horizon + 1,) + model.counts.shape)
    for t in range(horizon - 1, -1, -1):
        v = np.sum(target * q[t + 1], axis=1)
        q[t] = model.reward + gamma * model.transition @ v
    return q


def fitted_q_evaluation(data: Dataset, target: np.ndarray, gamma: float) -> float:
    """Tabular FQE, equivalently the direct (model-based) method."""
    q = finite_horizon_q(EmpiricalModel.fit(data), target, gamma, data.horizon)
    v0 = np.sum(target * q[0], axis=1)
    return float(np.mean(v0[data.states[:, 0]]))


def doubly_robust(
    data: Dataset,
    target: np.ndarray,
    gamma: float,
    weighted: bool = False,
    q_model: np.ndarray | None = None,
    folds: int = 2,
) -> float:
    """Sequential doubly robust estimator (Jiang & Li, 2016; Thomas & Brunskill).

    Without ``q_model`` the control variate is cross-fitted: each fold of
    episodes is corrected with a model fitted on the other folds.  A supplied
    ``q_model`` must have shape ``(horizon + 1, S, A)``.
    """
    n, horizon = data.states.shape
    if q_model is not None:
        q_hat = q_model[np.arange(horizon), data.states, data.actions]
        v_all = np.sum(target * q_model[:horizon], axis=2)
        v_hat = v_all[np.arange(horizon), data.states]
    else:
        if not 2 <= folds <= n:
            raise ValueError("folds must be between 2 and the number of episodes")
        q_hat = np.zeros((n, horizon))
        v_hat = np.zeros((n, horizon))
        fold = np.arange(n) % folds
        for k in range(folds):
            train = data.subset(np.nonzero(fold != k)[0])
            q = finite_horizon_q(EmpiricalModel.fit(train), target, gamma, horizon)
            held = np.nonzero(fold == k)[0]
            steps = np.arange(horizon)
            s, a = data.states[held], data.actions[held]
            q_hat[held] = q[steps, s, a]
            v_hat[held] = np.sum(target * q[:horizon], axis=2)[steps, s]

    cumulative = np.cumprod(importance_ratios(data, target), axis=1)
    previous = np.concatenate([np.ones((n, 1)), cumulative[:, :-1]], axis=1)
    w = _normalise(cumulative, weighted)
    w_prev = _normalise(previous, weighted)
    terms = w * (data.rewards - q_hat) + w_prev * v_hat
    return float(np.sum(terms * _discounts(horizon, gamma)))


def marginalized_importance_sampling(data: Dataset, target: np.ndarray, gamma: float) -> float:
    """Marginalised IS (Xie, Ma & Wang, 2019).

    Propagates the target's state distribution through time-dependent empirical
    transitions, so weights depend on state marginals instead of products of
    ratios.  Action probabilities are corrected with the logged ``mu``.
    """
    n, horizon = data.states.shape
    rho = importance_ratios(data, target)
    start = np.bincount(data.states[:, 0], minlength=data.n_states) / n
    d_target = start.copy()
    total = 0.0
    for t in range(horizon):
        s = data.states[:, t]
        visits = np.bincount(s, minlength=data.n_states).astype(float)
        safe = np.maximum(visits, 1.0)
        reward = np.bincount(s, weights=rho[:, t] * data.rewards[:, t], minlength=data.n_states)
        total += gamma**t * float(d_target @ (reward / safe))
        flow = np.zeros((data.n_states, data.n_states))
        np.add.at(flow, (s, data.next_states[:, t]), rho[:, t])
        d_target = d_target @ (flow / safe[:, None])
    return total


def effective_sample_size(data: Dataset, target: np.ndarray) -> float:
    """Kish effective sample size of the full-trajectory weights."""
    w = np.prod(importance_ratios(data, target), axis=1)
    denom = float(np.sum(w**2))
    return float(w.sum() ** 2 / denom) if denom > 0 else 0.0

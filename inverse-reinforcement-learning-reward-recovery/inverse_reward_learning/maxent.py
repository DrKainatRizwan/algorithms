"""Maximum entropy and maximum causal entropy inverse RL.

Both methods minimise a convex dual ``G(w) = E_s0[V_soft(s0; w)] - w @ mu_E``
plus an L2 penalty.  The gradient of ``G`` is the gap between the feature
expectations of the soft-optimal learner and those of the demonstrator.

* ``causal`` (Ziebart 2010) backs up ``E[V(s')]`` and respects the dynamics.
* ``trajectory`` (Ziebart 2008) backs up ``log E[exp V(s')]``, which treats
  transition noise as if the agent could partly choose it.  The two coincide
  on deterministic dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mdp import Array, TabularMDP, logsumexp

VARIANTS = ("causal", "trajectory")


@dataclass
class IRLResult:
    """Fitted reward weights, soft-optimal policy and optimisation trace."""

    weights: Array
    policy: Array
    feature_gap: list[float] = field(default_factory=list)
    objective: list[float] = field(default_factory=list)


def soft_backward(
    mdp: TabularMDP, reward: Array, variant: str = "causal"
) -> tuple[Array, Array, list[Array]]:
    """Soft value iteration.

    Returns the policy ``(H, S, A)``, the initial soft values ``V_0`` and, for
    each time step, the effective transition kernel seen by the forward pass.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if variant == "trajectory" and mdp.gamma != 1.0:
        raise ValueError("the trajectory distribution requires gamma == 1")
    policy = np.empty((mdp.horizon, mdp.n_states, mdp.n_actions))
    kernels: list[Array] = [mdp.transitions] * mdp.horizon
    v = np.zeros(mdp.n_states)
    with np.errstate(divide="ignore"):
        log_p = np.log(mdp.transitions)
    for t in range(mdp.horizon - 1, -1, -1):
        if variant == "causal":
            future = mdp.gamma * (mdp.transitions @ v)  # (A, S)
        else:
            joint = log_p + v[None, None, :]
            future = logsumexp(joint, axis=2)
            kernels[t] = np.exp(joint - future[:, :, None])
        q = reward[:, None] + future.T
        v = logsumexp(q, axis=1)
        policy[t] = np.exp(q - v[:, None])
    return policy, v, kernels


def soft_feature_expectations(
    mdp: TabularMDP, policy: Array, kernels: list[Array]
) -> Array:
    """Forward pass through possibly reweighted transition kernels."""
    d = mdp.start.copy()
    total = np.zeros(mdp.n_states)
    for t in range(mdp.horizon):
        total += mdp.gamma**t * d
        d = np.einsum("sa,asn->n", d[:, None] * policy[t], kernels[t])
    return total @ mdp.features


def dual_objective(
    mdp: TabularMDP,
    weights: Array,
    expert_mu: Array,
    l2: float = 0.0,
    variant: str = "causal",
) -> tuple[float, Array, Array]:
    """Value, gradient and soft-optimal policy of the penalised dual."""
    policy, v0, kernels = soft_backward(mdp, mdp.reward(weights), variant)
    value = float(mdp.start @ v0 - weights @ expert_mu + 0.5 * l2 * weights @ weights)
    grad = soft_feature_expectations(mdp, policy, kernels) - expert_mu + l2 * weights
    return value, grad, policy


def maxent_irl(
    mdp: TabularMDP,
    expert_mu: Array,
    variant: str = "causal",
    l2: float = 1e-3,
    iterations: int = 200,
    tol: float = 1e-5,
) -> IRLResult:
    """Fit reward weights by gradient descent with Armijo backtracking.

    The step length is doubled after every accepted iteration so that it
    tracks the local curvature of the convex objective.
    """
    w = np.zeros(mdp.n_features)
    value, grad, policy = dual_objective(mdp, w, expert_mu, l2, variant)
    result = IRLResult(w, policy)
    step = 0.1
    for _ in range(iterations):
        gap = float(np.linalg.norm(grad))
        result.feature_gap.append(gap)
        result.objective.append(value)
        if gap < tol:
            break
        while step > 1e-12:
            trial = w - step * grad
            new_value, new_grad, new_policy = dual_objective(
                mdp, trial, expert_mu, l2, variant
            )
            if new_value <= value - 0.5 * step * gap**2:
                break
            step *= 0.5
        else:
            break
        w, value, grad, policy = trial, new_value, new_grad, new_policy
        step *= 2.0
    result.weights, result.policy = w, policy
    return result

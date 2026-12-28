import itertools

import numpy as np
import pytest

import inverse_reward_learning as irl


def tiny_mdp(seed: int = 0, gamma: float = 0.9) -> irl.TabularMDP:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(3), size=(2, 3))
    return irl.TabularMDP(p, np.eye(3), np.array([0.5, 0.3, 0.2]), 3, gamma)


def test_backward_induction_matches_brute_force():
    mdp = tiny_mdp()
    reward = np.array([0.2, -1.0, 1.0])
    best = -np.inf
    for choice in itertools.product(range(2), repeat=9):
        policy = np.eye(2)[np.array(choice).reshape(3, 3)]
        best = max(best, irl.policy_value(mdp, policy, reward))
    assert irl.optimal_value(mdp, reward) == pytest.approx(best)


def test_value_is_linear_in_feature_expectations():
    mdp = irl.terrain_gridworld(size=4, seed=1, gamma=0.95)
    w = np.array([0.1, -0.5, 0.3, 1.0])
    q, _ = irl.q_values(mdp, mdp.reward(w))
    policy = irl.greedy_policy(q)
    mu = irl.feature_expectations(mdp, policy)
    assert w @ mu == pytest.approx(irl.policy_value(mdp, policy, mdp.reward(w)))


def test_sampled_features_converge_to_exact():
    mdp = irl.terrain_gridworld(size=4, horizon=6, seed=2)
    policy = np.full((6, 16, 5), 0.2)
    demos = irl.sample_trajectories(mdp, policy, 3000, seed=3)
    estimate = irl.empirical_feature_expectations(mdp, demos)
    np.testing.assert_allclose(
        estimate, irl.feature_expectations(mdp, policy), atol=0.08
    )


def test_invalid_mdp_rejected():
    with pytest.raises(ValueError):
        irl.TabularMDP(np.ones((1, 2, 2)), np.eye(2), np.array([1.0, 0.0]), 2)

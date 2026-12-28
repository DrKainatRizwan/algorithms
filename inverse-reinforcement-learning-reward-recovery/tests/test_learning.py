import numpy as np
import pytest

import inverse_reward_learning as irl
from inverse_reward_learning.maxent import soft_feature_expectations
from inverse_reward_learning.preferences import sigmoid

TRUE_W = np.array([0.0, -0.6, -0.3, 0.74])


@pytest.fixture(scope="module")
def world():
    mdp = irl.terrain_gridworld(size=5, horizon=10, seed=4)
    q, _ = irl.q_values(mdp, mdp.reward(TRUE_W))
    expert = irl.boltzmann_policy(q, 5.0)
    demos = irl.sample_trajectories(mdp, expert, 100, seed=5)
    return mdp, expert, demos


@pytest.mark.parametrize("variant", ["causal", "trajectory"])
def test_dual_gradient_matches_finite_differences(world, variant):
    mdp = world[0]
    mu = np.array([3.0, 2.0, 2.0, 3.0])
    w = np.array([0.3, -0.2, 0.5, 0.1])
    _, grad, _ = irl.dual_objective(mdp, w, mu, 0.1, variant)
    eps = 1e-5
    for k in range(4):
        e = eps * np.eye(4)[k]
        up = irl.dual_objective(mdp, w + e, mu, 0.1, variant)[0]
        down = irl.dual_objective(mdp, w - e, mu, 0.1, variant)[0]
        assert grad[k] == pytest.approx((up - down) / (2 * eps), abs=1e-5)


def test_variants_coincide_without_noise():
    mdp = irl.terrain_gridworld(size=4, slip=0.0, horizon=7, seed=6)
    reward = mdp.reward(TRUE_W)
    a = irl.soft_backward(mdp, reward, "causal")
    b = irl.soft_backward(mdp, reward, "trajectory")
    np.testing.assert_allclose(a[0], b[0])
    np.testing.assert_allclose(
        soft_feature_expectations(mdp, a[0], a[2]),
        soft_feature_expectations(mdp, b[0], b[2]),
    )


def test_maxent_matches_features_and_recovers_behaviour(world):
    mdp, _, demos = world
    mu = irl.empirical_feature_expectations(mdp, demos)
    result = irl.maxent_irl(mdp, mu, l2=1e-4)
    np.testing.assert_allclose(
        irl.feature_expectations(mdp, result.policy), mu, atol=0.02
    )
    assert np.all(np.diff(result.objective) <= 1e-12)
    true_r = mdp.reward(TRUE_W)
    assert irl.regret(mdp, true_r, mdp.reward(result.weights)) < 0.25


def test_projection_method_closes_the_feature_gap(world):
    mdp, expert, _ = world
    mu = irl.feature_expectations(mdp, expert)
    mix = irl.projection_method(mdp, mu, iterations=200, epsilon=0.02)
    assert np.linalg.norm(mix.feature_expectations - mu) <= 0.02
    assert mix.probabilities.sum() == pytest.approx(1.0)
    assert np.all(mix.probabilities >= 0)
    assert np.all(np.diff(mix.margins) <= 1e-9)


def test_mwal_with_signs_improves_on_noisy_expert():
    mdp = irl.terrain_gridworld(size=5, horizon=10, seed=4)
    q, _ = irl.q_values(mdp, mdp.reward(TRUE_W))
    mu = irl.feature_expectations(mdp, irl.boltzmann_policy(q, 1.0))
    mix = irl.mwal(mdp, mu, signs=np.array([-1, -1, -1, 1]), iterations=80)
    worst = np.min(np.array([-1, -1, -1, 1]) * (mix.feature_expectations - mu))
    assert worst > 0.0
    assert mix.value(TRUE_W) > TRUE_W @ mu


def test_bayesian_posterior_concentrates_near_truth(world):
    mdp, _, demos = world
    post = irl.bayesian_irl(mdp, demos, beta=5.0, n_samples=500, burn_in=300, seed=7)
    truth = TRUE_W / np.linalg.norm(TRUE_W)
    assert post.mean @ truth > 0.9
    assert 0.05 < post.acceptance_rate < 0.9
    np.testing.assert_allclose(np.linalg.norm(post.samples, axis=1), 1.0)
    low, high = post.credible_interval()
    assert np.all(low <= high)


def test_bradley_terry_recovers_weights():
    rng = np.random.default_rng(8)
    w = np.array([1.5, -1.0, 0.5])
    x = rng.normal(size=(4000, 3))
    y = (rng.random(4000) < sigmoid(x @ w)).astype(float)
    estimate, precision = irl.fit_bradley_terry(x, y, l2=1e-3)
    np.testing.assert_allclose(estimate, w, atol=0.15)
    assert np.all(np.linalg.eigvalsh(precision) > 0)


def test_preference_learning_finds_direction():
    features = np.random.default_rng(9).normal(size=(100, 4))
    returns = features @ TRUE_W
    w = irl.learn_from_preferences(
        features, lambda i, j: int(returns[i] > returns[j]), 60, seed=1
    )
    assert w @ TRUE_W / np.linalg.norm(w) / np.linalg.norm(TRUE_W) > 0.95


def test_behaviour_cloning_is_a_distribution_with_uniform_fallback(world):
    mdp, _, demos = world
    policy = irl.behaviour_cloning(mdp, demos[:1])
    np.testing.assert_allclose(policy.sum(axis=2), 1.0)
    unseen = np.setdiff1d(np.arange(mdp.n_states), demos[0].states)
    np.testing.assert_allclose(policy[0, unseen], 0.2)


def test_epic_ignores_shaping_and_scale_but_detects_negation():
    rng = np.random.default_rng(10)
    reward = rng.normal(size=(5, 3, 5))
    shaped = irl.shape_reward(2.5 * reward + 1.0, rng.normal(size=5) * 10, 0.9)
    assert irl.epic_distance(reward, shaped, 0.9) < 1e-6
    assert irl.epic_distance(reward, -reward, 0.9) == pytest.approx(1.0)


def test_potential_shaping_preserves_optimal_policy():
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.ones(4), size=(3, 4))
    reward = rng.normal(size=(4, 3, 4))
    potential = rng.normal(size=4) * 5

    def greedy(r: np.ndarray) -> np.ndarray:
        v = np.zeros(4)
        for _ in range(500):
            q = np.einsum("asn,san->sa", p, r) + 0.9 * (p @ v).T
            v = q.max(axis=1)
        return q.argmax(axis=1)

    np.testing.assert_array_equal(
        greedy(reward), greedy(irl.shape_reward(reward, potential, 0.9))
    )

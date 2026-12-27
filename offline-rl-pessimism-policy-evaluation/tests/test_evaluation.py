import itertools

import numpy as np
import pytest

from offline_rl import (
    Dataset, bootstrap_interval, collect, doubly_robust, empirical_bernstein_lower_bound,
    epsilon_greedy, fitted_q_evaluation, garnet, high_confidence_lower_bound,
    importance_sampling, marginalized_importance_sampling,
    per_decision_importance_sampling,
)
from offline_rl.evaluation import effective_sample_size, finite_horizon_q

MDP = garnet(8, 3, seed=11)
BEHAVIOUR = np.full((8, 3), 1 / 3)
TARGET = epsilon_greedy(MDP.optimal_policy(), 0.4)
HORIZON = 6


def _log(n, seed=0, policy=BEHAVIOUR):
    return collect(MDP, policy, n, HORIZON, np.random.default_rng(seed))


def test_on_policy_estimators_reduce_to_monte_carlo():
    data = _log(200)
    mc = float(np.mean(data.rewards @ (MDP.gamma ** np.arange(HORIZON))))
    for estimator in (importance_sampling, per_decision_importance_sampling):
        assert estimator(data, BEHAVIOUR, MDP.gamma) == pytest.approx(mc)
        assert estimator(data, BEHAVIOUR, MDP.gamma, weighted=True) == pytest.approx(mc)
    assert effective_sample_size(data, BEHAVIOUR) == pytest.approx(200)


@pytest.mark.parametrize(
    "estimator",
    [per_decision_importance_sampling, doubly_robust, fitted_q_evaluation,
     marginalized_importance_sampling],
)
def test_estimators_are_accurate_with_much_data(estimator):
    truth = MDP.value(TARGET, HORIZON)
    assert estimator(_log(20000), TARGET, MDP.gamma) == pytest.approx(truth, abs=0.05)


def test_per_decision_is_unbiased_by_exact_enumeration():
    """Sum over every trajectory of a two-step, two-state problem."""
    mdp = garnet(2, 2, branching=2, seed=1)
    mu = np.array([[0.7, 0.3], [0.4, 0.6]])
    pi = np.array([[0.2, 0.8], [0.9, 0.1]])
    expectation = 0.0
    for s0, a0, s1, a1, s2 in itertools.product(range(2), repeat=5):
        prob = (mdp.initial[s0] * mu[s0, a0] * mdp.transition[s0, a0, s1]
                * mu[s1, a1] * mdp.transition[s1, a1, s2])
        states, actions = np.array([[s0, s1]]), np.array([[a0, a1]])
        traj = Dataset(states, actions, mdp.reward[states, actions],
                       np.array([[s1, s2]]), mu[states, actions], 2, 2)
        expectation += prob * per_decision_importance_sampling(traj, pi, mdp.gamma)
    assert expectation == pytest.approx(mdp.value(pi, horizon=2))


def test_doubly_robust_with_zero_model_is_per_decision_is():
    data = _log(100)
    zero = np.zeros((HORIZON + 1, 8, 3))
    for weighted in (False, True):
        assert doubly_robust(data, TARGET, MDP.gamma, weighted, q_model=zero) == pytest.approx(
            per_decision_importance_sampling(data, TARGET, MDP.gamma, weighted))


def test_doubly_robust_with_true_model_has_lower_variance():
    class Exact:
        counts = np.ones((8, 3))
        reward, transition = MDP.reward, MDP.transition

    q = finite_horizon_q(Exact, TARGET, MDP.gamma, HORIZON)
    dr, pdis = [], []
    for seed in range(60):
        data = _log(50, seed)
        dr.append(doubly_robust(data, TARGET, MDP.gamma, q_model=q))
        pdis.append(per_decision_importance_sampling(data, TARGET, MDP.gamma))
    assert np.std(dr) < 0.5 * np.std(pdis)
    assert np.mean(dr) == pytest.approx(MDP.value(TARGET, HORIZON), abs=0.05)


def test_bootstrap_interval_brackets_point_estimate():
    data = _log(300)
    estimate = lambda d: fitted_q_evaluation(d, TARGET, MDP.gamma)
    low, high = bootstrap_interval(data, estimate, np.random.default_rng(0), 100)
    assert low < estimate(data) < high


def test_high_confidence_bound_is_below_truth():
    truth = MDP.value(TARGET, HORIZON)
    for seed in range(20):
        bound = high_confidence_lower_bound(_log(2000, seed), TARGET, MDP.gamma, r_min=0.0)
        assert bound <= truth
    assert bound > 0.3 * truth


def test_bound_validation():
    with pytest.raises(ValueError):
        empirical_bernstein_lower_bound(np.array([1.0]), 1.0, 0.05)
    with pytest.raises(ValueError):
        high_confidence_lower_bound(_log(10), TARGET, MDP.gamma, r_min=0.9)
    with pytest.raises(ValueError):
        doubly_robust(_log(10), TARGET, MDP.gamma, folds=1)

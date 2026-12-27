import numpy as np
import pytest

from offline_rl import (
    EmpiricalModel, TabularMDP, softmax_policy, bcq, behaviour_cloning, certainty_equivalence, cliff_grid, collect,
    conservative_q_learning, epsilon_greedy, garnet, noisy_arm_chain,
    pessimistic_value_iteration, spibb,
)


def _log(mdp, policy, episodes, horizon, seed=0):
    return collect(mdp, policy, episodes, horizon, np.random.default_rng(seed))


def _uniform(mdp):
    return np.full((mdp.n_states, mdp.n_actions), 1.0 / mdp.n_actions)


def test_policy_iteration_is_optimal():
    mdp = garnet(12, 3, seed=4)
    best = mdp.evaluate(mdp.optimal_policy())
    q = mdp.reward + mdp.gamma * mdp.transition @ best
    np.testing.assert_allclose(q.max(axis=1), best, atol=1e-8)


def test_long_finite_horizon_matches_infinite():
    mdp = garnet(8, 2, seed=1)
    assert mdp.value(_uniform(mdp), horizon=300) == pytest.approx(mdp.value(_uniform(mdp)), abs=1e-8)


def test_empirical_model_counts_and_rows():
    mdp = garnet(10, 3, seed=2)
    data = _log(mdp, _uniform(mdp), 50, 20)
    model = EmpiricalModel.fit(data)
    assert model.counts.sum() == 1000
    np.testing.assert_allclose(model.transition.sum(axis=2), 1.0)


def test_empirical_model_converges():
    mdp = garnet(6, 2, seed=3)
    model = EmpiricalModel.fit(_log(mdp, _uniform(mdp), 4000, 25))
    assert np.abs(model.transition - mdp.transition).max() < 0.03
    np.testing.assert_allclose(model.reward, mdp.reward, atol=1e-10)


def test_all_planners_solve_well_covered_data():
    mdp = garnet(10, 3, seed=5)
    data = _log(mdp, _uniform(mdp), 2000, 30)
    best = mdp.value(mdp.optimal_policy())
    results = [
        certainty_equivalence(data, mdp.gamma),
        pessimistic_value_iteration(data, mdp.gamma, (0, 1), scale=0.1),
        spibb(data, mdp.gamma, n_min=20),
        bcq(data, mdp.gamma, threshold=0.5),
        conservative_q_learning(data, mdp.gamma, (0, 1), alpha=0.05),
    ]
    for result in results:
        np.testing.assert_allclose(result.policy.sum(axis=1), 1.0)
        assert mdp.value(result.policy) > best - 0.05


def test_weissman_values_are_certified_lower_bounds():
    mdp = garnet(5, 2, branching=2, gamma=0.5, seed=0)
    for seed in range(5):
        data = _log(mdp, _uniform(mdp), 3000, 10, seed)
        result = pessimistic_value_iteration(data, mdp.gamma, (0, 1), kind="weissman")
        true_v = mdp.evaluate(result.policy)
        bound = result.q.max(axis=1)
        assert np.all(bound <= true_v + 1e-9)
        assert bound.max() > 0.2  # the certificate is not vacuous


def test_pessimism_beats_certainty_equivalence_on_noisy_arms():
    mdp = noisy_arm_chain()
    behaviour = epsilon_greedy(np.eye(8)[np.zeros(6, dtype=int)], 0.2)
    greedy, careful = [], []
    for seed in range(20):
        data = _log(mdp, behaviour, 40, 30, seed)
        greedy.append(mdp.value(certainty_equivalence(data, mdp.gamma).policy))
        lcb = pessimistic_value_iteration(data, mdp.gamma, (-2, 2), scale=0.3)
        careful.append(mdp.value(lcb.policy))
    assert np.mean(careful) > np.mean(greedy) + 0.3


def test_spibb_limits():
    mdp = garnet(10, 3, seed=6)
    data = _log(mdp, _uniform(mdp), 100, 20)
    cloned = behaviour_cloning(data).policy
    np.testing.assert_allclose(spibb(data, mdp.gamma, n_min=10**9).policy, cloned)
    free = spibb(data, mdp.gamma, n_min=0)
    greedy = certainty_equivalence(data, mdp.gamma)
    model = EmpiricalModel.fit(data)
    assert model.counts.min() > 0
    np.testing.assert_array_equal(free.policy.argmax(1), greedy.policy.argmax(1))


def test_spibb_keeps_baseline_mass_on_rare_pairs():
    mdp = garnet(10, 4, seed=7)
    behaviour = epsilon_greedy(mdp.optimal_policy(), 0.3)
    data = _log(mdp, behaviour, 60, 20)
    policy = spibb(data, mdp.gamma, n_min=15, behaviour=behaviour).policy
    rare = EmpiricalModel.fit(data).counts < 15
    np.testing.assert_allclose(policy[rare], behaviour[rare])


@pytest.mark.parametrize("planner", ["pessimistic", "bcq", "cql"])
def test_supported_planners_never_choose_unseen_actions(planner):
    mdp = cliff_grid(4)
    data = _log(mdp, _uniform(mdp), 10, 15, seed=8)
    counts = EmpiricalModel.fit(data).counts
    result = {
        "pessimistic": lambda: pessimistic_value_iteration(data, mdp.gamma, (-1, 1), scale=0.1),
        "bcq": lambda: bcq(data, mdp.gamma, threshold=0.0),
        "cql": lambda: conservative_q_learning(data, mdp.gamma, (-1, 1)),
    }[planner]()
    visited = np.nonzero(counts.sum(axis=1))[0]
    assert np.all(counts[visited, result.policy.argmax(axis=1)[visited]] > 0)


@pytest.mark.parametrize("alpha", [0.05, 0.5, 2.0])
def test_cql_underestimates_its_soft_policy_in_the_data_model(alpha):
    mdp = garnet(8, 3, seed=9)
    data = _log(mdp, epsilon_greedy(mdp.optimal_policy(), 0.5), 100, 20)
    result = conservative_q_learning(data, mdp.gamma, (0, 1), alpha=alpha)
    assert result.iterations < 3000
    model = EmpiricalModel.fit(data)
    soft = softmax_policy(result.q, 1.0)
    in_model = TabularMDP(model.transition, model.reward, mdp.initial, mdp.gamma)
    values = np.sum(soft * result.q, axis=1)
    assert np.all(values <= in_model.evaluate(soft) + 1e-4)


def test_cql_penalty_lowers_values():
    mdp = garnet(8, 3, seed=9)
    data = _log(mdp, epsilon_greedy(mdp.optimal_policy(), 0.5), 100, 20)
    values = []
    for alpha in (0.01, 1.0):
        q = conservative_q_learning(data, mdp.gamma, (0, 1), alpha=alpha).q
        values.append(np.sum(softmax_policy(q, 1.0) * q, axis=1).mean())
    assert values[1] < values[0]


def test_invalid_arguments():
    mdp = garnet(5, 2)
    data = _log(mdp, _uniform(mdp), 5, 5)
    with pytest.raises(ValueError):
        bcq(data, 0.9, threshold=2.0)
    with pytest.raises(ValueError):
        pessimistic_value_iteration(data, 0.9, (0, 1), kind="bogus")

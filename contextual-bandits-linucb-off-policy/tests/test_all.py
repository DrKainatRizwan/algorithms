import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from contextual_bandits import *
from contextual_bandits.policies import _sample_from


def test_sherman_morrison_matches_direct_solve():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 4)); y = rng.standard_normal(50)
    est = RidgeEstimator(4, 0.5)
    for x, r in zip(X, y):
        est.update(x, r)
    direct = np.linalg.solve(0.5 * np.eye(4) + X.T @ X, X.T @ y)
    assert np.allclose(est.theta, direct)
    assert np.allclose(est.A_inv, np.linalg.inv(0.5 * np.eye(4) + X.T @ X))


def test_width_shrinks_with_data():
    est = RidgeEstimator(3); x = np.array([1.0, 0, 0]); w0 = est.width(x)
    for _ in range(20):
        est.update(x, 1.0)
    assert est.width(x) < w0 / 3


def test_invalid_lambda():
    with pytest.raises(ValueError):
        RidgeEstimator(2, 0.0)


def test_env_shapes_and_unit_contexts():
    env = LinearBanditEnv(4, 6, seed=1)
    X = env.sample_contexts(10)
    assert X.shape == (10, 6) and np.allclose(np.linalg.norm(X, axis=1), 1)
    assert env.mean_rewards(X).shape == (10, 4)
    assert np.all(env.optimal_values(X) >= env.mean_rewards(X)[:, 0])


def test_logistic_env_probabilities():
    env = LogisticBanditEnv(3, 5, seed=2)
    M = env.mean_rewards(env.sample_contexts(100))
    assert M.min() > 0 and M.max() < 1
    r = env.sample_rewards(env.sample_contexts(50), np.zeros(50, int))
    assert set(np.unique(r)) <= {0.0, 1.0}


def test_softmax_and_greedy_probs_sum_to_one():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((4, 5)); X = rng.standard_normal((20, 5))
    for pol in (SoftmaxPolicy(W, 0.5), GreedyPolicy(W, 0.2), RandomPolicy(4)):
        P = pol.probs(X)
        assert np.allclose(P.sum(axis=1), 1) and (P >= 0).all()
    assert GreedyPolicy(W, 0.2).probs(X).min() == pytest.approx(0.05)


def test_sampling_matches_probabilities():
    rng = np.random.default_rng(3)
    P = np.tile([0.2, 0.5, 0.3], (60000, 1))
    freq = np.bincount(_sample_from(P, rng), minlength=3) / 60000
    assert np.allclose(freq, [0.2, 0.5, 0.3], atol=0.01)


def test_linucb_beats_random_and_has_sublinear_regret():
    make_env = lambda s: LinearBanditEnv(5, 6, 0.1, seed=s)
    ucb = run_many(make_env, lambda e: LinUCB(5, 6, alpha=0.5), 1500, [0, 1])
    rnd = run_many(make_env, lambda e: RandomPolicy(5), 1500, [0, 1])
    assert ucb[-1] < 0.25 * rnd[-1]
    # per-round regret in the second half is much lower than the first
    assert (ucb[-1] - ucb[749]) < 0.5 * ucb[749]


def test_thompson_and_egreedy_learn():
    make_env = lambda s: LinearBanditEnv(4, 5, 0.1, seed=s)
    rnd = run_many(make_env, lambda e: RandomPolicy(4), 1000, [0, 1])
    for mk in (lambda e: LinearThompson(4, 5, 0.1), lambda e: EpsilonGreedyLinear(4, 5, 0.05)):
        assert run_many(make_env, mk, 1000, [0, 1])[-1] < 0.3 * rnd[-1]


def test_run_online_deterministic():
    env1, env2 = LinearBanditEnv(seed=5), LinearBanditEnv(seed=5)
    a = run_online(env1, LinUCB(5, 8), 200, seed=1).regret
    b = run_online(env2, LinUCB(5, 8), 200, seed=1).regret
    assert np.array_equal(a, b) and (a >= -1e-12).all()


@pytest.fixture(scope="module")
def ope_setup():
    env = LinearBanditEnv(5, 6, 0.2, seed=11)
    rng = np.random.default_rng(0)
    logger = SoftmaxPolicy(np.random.default_rng(1).standard_normal((5, 6)), 1.0)
    target = SoftmaxPolicy(env.theta * 2, 0.5)
    data = collect_logged_data(env, logger, 40000, rng)
    truth = true_value(env, target, env.sample_contexts(40000))
    return env, logger, target, data, truth


def test_ips_snips_close_to_truth(ope_setup):
    env, _, target, data, truth = ope_setup
    P = target.probs(data.X)
    assert abs(ips(data, P) - truth) < 0.04
    assert abs(snips(data, P) - truth) < 0.04


def test_dm_and_dr_close_to_truth(ope_setup):
    env, _, target, data, truth = ope_setup
    P = target.probs(data.X); model = fit_reward_model(data, 5)
    assert abs(direct_method(data, P, model) - truth) < 0.03
    assert abs(doubly_robust(data, P, model) - truth) < 0.03


def test_dr_robust_to_bad_reward_model(ope_setup):
    _, _, target, data, truth = ope_setup
    P = target.probs(data.X)
    bad = lambda X: np.full((len(X), 5), 5.0)
    assert abs(direct_method(data, P, bad) - truth) > 3
    assert abs(doubly_robust(data, P, bad) - truth) < 0.15


def test_dr_has_lower_variance_than_ips():
    env = LinearBanditEnv(5, 6, 0.2, seed=11)
    logger = SoftmaxPolicy(np.random.default_rng(1).standard_normal((5, 6)), 1.0)
    target = SoftmaxPolicy(env.theta * 2, 0.5)
    i, d = [], []
    for s in range(15):
        data = collect_logged_data(env, logger, 600, np.random.default_rng(s))
        P = target.probs(data.X)
        i.append(ips(data, P)); d.append(doubly_robust(data, P, fit_reward_model(data, 5)))
    assert np.var(d) < np.var(i)


def test_identical_policies_give_unit_weights_and_full_ess(ope_setup):
    _, logger, _, data, _ = ope_setup
    P = logger.probs(data.X)
    assert effective_sample_size(data, P) == pytest.approx(len(data))
    assert ips(data, P) == pytest.approx(data.rewards.mean())


def test_clipping_reduces_ips_magnitude_and_ess_below_n(ope_setup):
    _, _, target, data, _ = ope_setup
    P = target.probs(data.X)
    assert effective_sample_size(data, P) < len(data)
    assert abs(ips(data, P, clip=0.5)) <= abs(ips(data, P, clip=None)) + 1.0
    assert ips(data, P, clip=1e-9) == pytest.approx(0, abs=1e-6)


def test_bootstrap_ci_covers_truth(ope_setup):
    _, _, target, data, truth = ope_setup
    sub = LoggedData(data.X[:4000], data.actions[:4000], data.rewards[:4000], data.propensities[:4000])
    P = target.probs(sub.X)
    lo, hi = bootstrap_ci(sub, snips, P, np.random.default_rng(0), n_boot=100)
    assert lo < truth < hi and hi - lo < 0.2

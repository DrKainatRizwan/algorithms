import numpy as np
import pytest

from eligibility_traces import (CliffWalking, Episode, MountainCar, RandomWalk,
                                TileCoder, TraceAgent, greedy_path,
                                lambda_returns, n_step_td,
                                offline_lambda_return, online_lambda_return,
                                rms_error, td_lambda, true_online_td_lambda)
from eligibility_traces.experiments import mountain_car_steps


def random_episode(seed=0, T=7, d=5):
    rng = np.random.default_rng(seed)
    return Episode(rng.normal(size=(T, d)), rng.normal(size=T))


def test_random_walk_true_values_small_chain():
    v = RandomWalk(5, 0.0, 1.0).true_values()
    assert np.allclose(v, np.arange(1, 6) / 6)


def test_random_walk_episode_shapes():
    ep = RandomWalk(19, seed=3).run_episode()
    assert ep.X.shape == (len(ep), 19) and np.all(ep.X.sum(1) == 1)
    assert ep.R[-1] in (-1.0, 1.0) and np.all(ep.R[:-1] == 0)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9, 1.0])
def test_forward_equals_backward_offline(lam):
    ep = random_episode(1)
    w0 = np.random.default_rng(2).normal(size=5)
    a = offline_lambda_return(ep, w0, 0.05, 0.95, lam)
    b = td_lambda(ep, w0, 0.05, 0.95, lam, "accumulating", offline=True)
    assert np.allclose(a, b)


def test_lambda_one_is_monte_carlo_return():
    ep = random_episode(4)
    w = np.random.default_rng(5).normal(size=5)
    G = lambda_returns(ep, w, 0.9, 1.0)
    mc = np.array([sum(0.9 ** (k - t) * ep.R[k] for k in range(t, len(ep)))
                   for t in range(len(ep))])
    assert np.allclose(G, mc)


def test_lambda_zero_is_one_step_td():
    ep = random_episode(6)
    w = np.random.default_rng(7).normal(size=5)
    G = lambda_returns(ep, w, 0.9, 0.0)
    Xp = np.vstack([ep.X, np.zeros(5)])
    assert np.allclose(G, ep.R + 0.9 * (Xp[1:] @ w))


def test_td_lambda_zero_matches_plain_td0():
    ep = random_episode(8)
    w0 = np.zeros(5)
    w = w0.copy()
    Xp = np.vstack([ep.X, np.zeros(5)])
    for t in range(len(ep)):
        d = ep.R[t] + 0.9 * w @ Xp[t + 1] - w @ Xp[t]
        w = w + 0.1 * d * Xp[t]
    assert np.allclose(w, td_lambda(ep, w0, 0.1, 0.9, 0.0))


@pytest.mark.parametrize("lam", [0.0, 0.4, 0.8, 1.0])
def test_true_online_equals_online_lambda_return(lam):
    ep = random_episode(9, T=6)
    w0 = np.random.default_rng(10).normal(size=5) * 0.1
    a = true_online_td_lambda(ep, w0, 0.1, 0.9, lam)
    b = online_lambda_return(ep, w0, 0.1, 0.9, lam)
    assert np.allclose(a, b, atol=1e-10)


def test_true_online_lambda_zero_is_td0():
    ep = random_episode(11)
    w0 = np.zeros(5)
    assert np.allclose(true_online_td_lambda(ep, w0, 0.1, 0.9, 0.0),
                       td_lambda(ep, w0, 0.1, 0.9, 0.0))


def test_n_step_one_equals_td0():
    ep = random_episode(12)
    w0 = np.zeros(5)
    assert np.allclose(n_step_td(ep, w0, 0.1, 0.9, 1),
                       td_lambda(ep, w0, 0.1, 0.9, 0.0))


def test_replacing_trace_is_capped_below_accumulating():
    X = np.array([[1.0, 0], [1.0, 0], [1.0, 0], [0, 1.0]])
    ep = Episode(X, np.array([0.0, 0.0, 0.0, 1.0]))
    w_acc = td_lambda(ep, np.zeros(2), 0.5, 1.0, 1.0, "accumulating")
    w_rep = td_lambda(ep, np.zeros(2), 0.5, 1.0, 1.0, "replacing")
    assert w_acc[0] > w_rep[0] > 0


def test_td_lambda_converges_on_random_walk():
    env = RandomWalk(9, seed=0)
    v = env.true_values()
    w = np.zeros(9)
    avg = np.zeros(9)
    for k in range(3000):
        w = true_online_td_lambda(env.run_episode(), w, 0.02, 1.0, 0.8)
        if k >= 1500:
            avg += w / 1500
    assert rms_error(avg, v) < 0.06


def test_intermediate_lambda_beats_extremes_early():
    from eligibility_traces.experiments import best_over_alpha
    al = [0.1, 0.2, 0.4, 0.6]
    kw = dict(episodes=10, runs=10, seed=1)
    e0 = best_over_alpha("accumulating", 0.0, al, **kw)[1]
    e1 = best_over_alpha("accumulating", 1.0, al, **kw)[1]
    em = best_over_alpha("accumulating", 0.8, al, **kw)[1]
    assert em < e0 and em < e1


def test_unknown_trace_rejected():
    with pytest.raises(ValueError):
        td_lambda(random_episode(), np.zeros(5), 0.1, 1.0, 0.5, "bogus")
    with pytest.raises(ValueError):
        TraceAgent(3, 2, method="nope")


def test_tile_coder_properties():
    tc = TileCoder([0, 0], [1, 1], bins=4, n_tilings=5)
    idx = tc.active((0.3, 0.7))
    assert len(set(idx)) == 5 and idx.max() < tc.size
    assert tc.features((0.3, 0.7)).sum() == 5
    near = set(tc.active((0.31, 0.7))) & set(idx)
    far = set(tc.active((0.95, 0.05))) & set(idx)
    assert len(near) > len(far)
    assert tc.features((-5, 5)).sum() == 5


def test_cliff_dynamics():
    env = CliffWalking()
    env.reset()
    s, r, done = env.step(1)
    assert r == -100 and s == env.encode(env.start) and not done
    s, r, done = env.step(0)
    assert r == -1 and env.pos == (2, 0)


def test_true_online_sarsa_zero_equals_sarsa_zero():
    feats = lambda s: np.eye(48)[s]  # noqa: E731
    a = TraceAgent(48, 4, alpha=0.2, lam=0.0, method="sarsa", seed=3)
    b = TraceAgent(48, 4, alpha=0.2, lam=0.0, method="true_online", seed=3)
    a.train(CliffWalking(), feats, 15, max_steps=300)
    b.train(CliffWalking(), feats, 15, max_steps=300)
    assert np.allclose(a.W, b.W)


@pytest.mark.parametrize("method", ["sarsa", "watkins", "true_online"])
def test_cliff_agents_reach_goal(method):
    feats = lambda s: np.eye(48)[s]  # noqa: E731
    agent = TraceAgent(48, 4, alpha=0.3, lam=0.8, epsilon=0.1, method=method,
                       trace="replacing", seed=1)
    agent.train(CliffWalking(), feats, 300, max_steps=2000)
    path, ok = greedy_path(agent, CliffWalking(), feats)
    assert ok and len(path) <= 40


def test_traces_speed_up_mountain_car():
    base = mountain_car_steps("true_online", 0.0, episodes=15, seed=2)
    lam = mountain_car_steps("true_online", 0.9, episodes=15, seed=2)
    assert np.mean(lam) < np.mean(base)
    assert lam[-1] < lam[0]


def test_mountain_car_goal_flag():
    env = MountainCar(seed=0, max_steps=5)
    env.reset()
    for _ in range(5):
        _, _, done = env.step(1)
    assert done and not env.reached_goal

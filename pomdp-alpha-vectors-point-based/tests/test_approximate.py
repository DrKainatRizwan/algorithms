import numpy as np
import pytest

from pomdp_planning import (POMCP, FiniteStateController, SawtoothBound, backup,
                            blind_policy_vectors, evaluate_policy, fib_q, hallway, hsvi,
                            incremental_pruning, machine_maintenance, mdp_q, pbvi, perseus,
                            qmdp_vectors, random_pomdp, rock_sample, tiger)


@pytest.fixture(scope="module")
def solved():
    m = random_pomdp(3, 3, 2, gamma=0.8, seed=11)
    return m, incremental_pruning(m, epsilon=1e-3)


def test_bounds_bracket_the_optimum(solved):
    m, exact = solved
    low = blind_policy_vectors(m)
    q_mdp, q_fib = mdp_q(m), fib_q(m)
    assert np.all(q_fib <= q_mdp + 1e-8)
    for b in np.random.default_rng(0).dirichlet(np.ones(3), size=50):
        v = exact.alphas.value(b)
        assert low.value(b) <= v + exact.error_bound
        assert v <= np.max(b @ q_fib) + exact.error_bound
        assert np.max(b @ q_fib) <= np.max(b @ q_mdp) + 1e-8


def test_point_backup_improves_blind_bound():
    m = tiger()
    low = blind_policy_vectors(m)
    vec, _ = backup(m, low, m.b0)
    assert vec @ m.b0 >= low.value(m.b0)


@pytest.mark.parametrize("solver", [pbvi, perseus])
def test_point_based_solvers_approach_exact_value(solved, solver):
    m, exact = solved
    alphas, beliefs = solver(m, seed=0)
    for b in beliefs[:40]:
        assert alphas.value(b) <= exact.alphas.value(b) + exact.error_bound + 1e-8
    assert alphas.value(m.b0) == pytest.approx(exact.alphas.value(m.b0), abs=0.05)


def test_hsvi_certifies_tiger():
    m = tiger()
    res = hsvi(m, epsilon=0.05, max_trials=500)
    assert res.gap <= 0.05
    assert res.lower_value <= 19.3714 <= res.upper_value + 1e-4
    lows, highs = zip(*res.history)
    assert np.all(np.diff(lows) >= -1e-8)
    assert np.all(np.diff(highs) <= 1e-8)


def test_sawtooth_interpolation():
    m = tiger()
    bound = SawtoothBound(m, q_init=np.full((2, 3), 10.0))
    bound.add(np.array([0.5, 0.5]), 4.0)
    assert bound.value(np.array([0.5, 0.5])) == pytest.approx(4.0)
    assert bound.value(np.array([0.75, 0.25])) == pytest.approx(7.0)
    assert bound.value(np.array([1.0, 0.0])) == pytest.approx(10.0)


def test_controller_value_is_achievable_lower_bound(solved):
    m, exact = solved
    alphas, _ = pbvi(m, seed=0)
    fsc = FiniteStateController(m, alphas)
    value = fsc.value(m.b0)
    assert value <= exact.alphas.value(m.b0) + exact.error_bound
    assert value >= blind_policy_vectors(m).value(m.b0) - 1e-8


@pytest.mark.parametrize("solver", [pbvi, perseus])
def test_controller_achieves_the_claimed_value_on_hallway(solver):
    m = hallway()
    alphas, _ = solver(m)
    value = FiniteStateController(m, alphas).value(m.b0)
    assert value >= alphas.value(m.b0) - 1e-3
    assert value <= 3.800


def test_greedy_policy_does_not_procrastinate():
    m = hallway()
    alphas, _ = perseus(m)
    result = evaluate_policy(m, alphas.action, episodes=400, seed=6)
    assert result.mean > 3.0
    assert result.mean_length < 20


def test_simulation_agrees_with_computed_value():
    m = tiger()
    alphas, _ = pbvi(m, seed=0)
    result = evaluate_policy(m, alphas.action, episodes=1500, horizon=120, seed=2)
    assert abs(result.mean - 19.37) < 4 * result.stderr


def test_information_gathering_beats_qmdp():
    m = hallway()
    good = hsvi(m, epsilon=0.1, max_trials=150)
    informed = evaluate_policy(m, good.alphas.action, episodes=600, seed=4)
    greedy = evaluate_policy(m, qmdp_vectors(m).action, episodes=600, seed=4)
    assert informed.mean > greedy.mean


def test_maintenance_policy_replaces_broken_machine():
    m = machine_maintenance()
    alphas, _ = perseus(m, seed=1)
    assert alphas.action(np.array([1.0, 0.0, 0.0])) == 0
    assert alphas.action(np.array([0.0, 0.0, 1.0])) == 2


def test_rock_sample_policy_beats_leaving_immediately():
    m = rock_sample()
    alphas, _ = perseus(m, n_beliefs=200, sweeps=30, seed=0)
    leave = 10 * m.gamma**3
    assert alphas.value(m.b0) > leave + 1.0


def test_pomcp_listens_then_opens_correct_door():
    m = tiger()
    agent = POMCP(m, simulations=3000, exploration=110.0, depth=20, particles=1000, seed=0)
    assert agent.act() == 0
    for _ in range(4):
        agent.observe(0, 0)
    assert agent.belief()[0] > 0.97
    assert agent.act() == 2

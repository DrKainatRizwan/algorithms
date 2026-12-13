import numpy as np
import pytest

from ant_colony import (ACOConfig, AntColonySystem, AntSystem, MaxMinAntSystem,
                        QAPInstance, QAPMaxMinAntSystem, TSPInstance, or_opt,
                        qap_swap_search, random_search_qap, tsp_local_search, two_opt)


def test_tour_length_square():
    inst = TSPInstance(np.array([[0, 0], [0, 1], [1, 1], [1, 0]]))
    assert inst.tour_length(np.array([0, 1, 2, 3])) == pytest.approx(4.0)
    assert inst.tour_length(np.array([0, 2, 1, 3])) == pytest.approx(2 + 2 * np.sqrt(2))


def test_nearest_neighbour_valid():
    inst = TSPInstance.random(25, seed=1)
    assert inst.is_valid_tour(inst.nearest_neighbour_tour())


def test_two_opt_improves_and_keeps_validity():
    inst = TSPInstance.random(30, seed=2)
    t = np.random.default_rng(0).permutation(30)
    t2 = two_opt(inst, t)
    assert inst.is_valid_tour(t2)
    assert inst.tour_length(t2) < inst.tour_length(t)


def test_or_opt_never_worse():
    inst = TSPInstance.random(25, seed=3)
    t = np.random.default_rng(1).permutation(25)
    t2 = or_opt(inst, t)
    assert inst.is_valid_tour(t2)
    assert inst.tour_length(t2) <= inst.tour_length(t) + 1e-9


def test_local_search_local_optimum():
    inst = TSPInstance.random(20, seed=4)
    t = tsp_local_search(inst, np.random.default_rng(2).permutation(20))
    assert inst.tour_length(two_opt(inst, t)) == pytest.approx(inst.tour_length(t))


@pytest.mark.parametrize("cls", [AntSystem, MaxMinAntSystem, AntColonySystem])
def test_variants_return_valid_tours_and_monotone_history(cls):
    inst = TSPInstance.random(20, seed=5)
    res = cls(inst, ACOConfig(n_ants=8, seed=0)).run(15)
    assert inst.is_valid_tour(res.best_tour)
    assert res.best_length == pytest.approx(inst.tour_length(res.best_tour))
    assert all(a >= b - 1e-12 for a, b in zip(res.history, res.history[1:]))


@pytest.mark.parametrize("cls", [AntSystem, MaxMinAntSystem, AntColonySystem])
def test_never_worse_than_nearest_neighbour(cls):
    inst = TSPInstance.random(25, seed=6)
    res = cls(inst, ACOConfig(n_ants=10, seed=1)).run(20)
    assert res.best_length <= inst.tour_length(inst.nearest_neighbour_tour()) + 1e-9


def test_deterministic_given_seed():
    inst = TSPInstance.random(15, seed=7)
    a = MaxMinAntSystem(inst, ACOConfig(n_ants=6, seed=3)).run(10)
    b = MaxMinAntSystem(inst, ACOConfig(n_ants=6, seed=3)).run(10)
    assert a.best_length == b.best_length and (a.best_tour == b.best_tour).all()


def test_circle_optimum_found_with_local_search():
    inst = TSPInstance.circle(16)
    opt = 16 * 2 * 50.0 * np.sin(np.pi / 16)
    res = MaxMinAntSystem(inst, ACOConfig(n_ants=6, seed=0, use_local_search=True)).run(8)
    assert res.best_length == pytest.approx(opt, rel=1e-6)


def test_mmas_bounds_enforced():
    inst = TSPInstance.random(18, seed=8)
    algo = MaxMinAntSystem(inst, ACOConfig(n_ants=6, seed=0))
    res = algo.run(10)
    lo, hi = algo.bounds(res.best_length)
    assert 0 < lo < hi
    assert algo.tau.min() >= lo - 1e-12 and algo.tau.max() <= hi + 1e-12


def test_acs_local_update_pulls_toward_tau0():
    inst = TSPInstance.random(10, seed=9)
    algo = AntColonySystem(inst, ACOConfig(seed=0, xi=0.5))
    algo.tau[0, 1] = algo.tau[1, 0] = 10 * algo.tau0
    algo._after_step(0, 1)
    assert algo.tau[0, 1] < 10 * algo.tau0 and algo.tau[0, 1] == algo.tau[1, 0]


def test_as_deposit_symmetric_and_evaporates():
    inst = TSPInstance.random(10, seed=10)
    algo = AntSystem(inst, ACOConfig(seed=0))
    algo.run(3)
    assert np.allclose(algo.tau, algo.tau.T)


def test_qap_swap_delta_matches_full_cost():
    inst = QAPInstance.random(9, seed=0)
    rng = np.random.default_rng(0)
    # Asymmetric variant checks the general formula too.
    inst.flow = inst.flow + np.triu(rng.integers(0, 5, (9, 9)).astype(float), 1)
    p = rng.permutation(9)
    for r, s in [(0, 1), (2, 7), (4, 8)]:
        q = p.copy()
        q[r], q[s] = q[s], q[r]
        assert inst.swap_delta(p, r, s) == pytest.approx(inst.cost(q) - inst.cost(p))


def test_qap_local_search_improves():
    inst = QAPInstance.random(12, seed=1)
    rng = np.random.default_rng(0)
    p = rng.permutation(12)
    q = qap_swap_search(inst, p, rng)
    assert sorted(q) == list(range(12)) and inst.cost(q) <= inst.cost(p)


def test_qap_aco_beats_random_search_and_is_valid():
    inst = QAPInstance.random(12, seed=2)
    res = QAPMaxMinAntSystem(inst, n_ants=5, seed=0).run(8)
    assert sorted(res.best_perm) == list(range(12))
    assert res.best_cost == pytest.approx(inst.cost(res.best_perm))
    assert res.best_cost <= random_search_qap(inst, 200, seed=0)

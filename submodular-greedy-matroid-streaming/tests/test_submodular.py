import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from submodular_opt import (Coverage, FacilityLocation, GraphCut, GraphicMatroid,  # noqa: E402
                            LogDeterminant, PartitionMatroid, UniformMatroid,
                            brute_force, continuous_greedy, double_greedy,
                            gradient, greedi, greedy, knapsack_greedy, lazy_greedy,
                            local_search, matroid_greedy, pipage_round,
                            random_coverage, random_graph_cut, random_greedy,
                            rbf_similarity, sieve_streaming, stochastic_greedy,
                            threshold_greedy, total_curvature, upper_bound)

E = 1.0 - 1.0 / np.e


def objectives(n: int = 7):
    points = np.random.default_rng(3).random((n, 2))
    sim = rbf_similarity(points, 0.3)
    return [random_coverage(n, 20, 0.2, seed=1), FacilityLocation(sim),
            random_graph_cut(n, 0.6, seed=2), LogDeterminant(sim, 0.5)]


def direct_value(f, s):
    s = list(s)
    if not s:
        return 0.0
    if isinstance(f, Coverage):
        return float(f.weights[f.incidence[s].any(axis=0)].sum())
    if isinstance(f, FacilityLocation):
        return float(f.similarity[:, s].max(axis=1).sum())
    if isinstance(f, GraphCut):
        rest = [v for v in range(f.n) if v not in s]
        return float(f.weights[np.ix_(s, rest)].sum())
    return float(np.linalg.slogdet(f.matrix[np.ix_(s, s)])[1])


def all_subsets(n):
    for size in range(n + 1):
        yield from combinations(range(n), size)


@pytest.mark.parametrize("index", range(4))
def test_incremental_oracles_match_direct_evaluation_and_are_submodular(index):
    f = objectives()[index]
    table = {frozenset(s): direct_value(f, s) for s in all_subsets(f.n)}
    for s, v in table.items():
        assert f.value(sorted(s)) == pytest.approx(v, abs=1e-9)
        for a, b in combinations(set(range(f.n)) - s, 2):
            assert table[s | {a}] - v >= table[s | {a, b}] - table[s | {b}] - 1e-9


@pytest.mark.parametrize("index", range(4))
def test_multilinear_closed_forms_match_enumeration(index):
    f = objectives()[index]
    x = np.random.default_rng(5).random(f.n)
    exact = 0.0
    for s in all_subsets(f.n):
        mask = np.isin(np.arange(f.n), s)
        exact += np.prod(np.where(mask, x, 1 - x)) * direct_value(f, s)
    estimate = f.multilinear(x, samples=4000, rng=np.random.default_rng(1))
    tolerance = 0.03 * exact if isinstance(f, LogDeterminant) else 1e-9
    assert estimate == pytest.approx(exact, abs=tolerance)


@pytest.mark.parametrize("seed", range(5))
def test_greedy_variants_meet_guarantee(seed):
    f = random_coverage(12, 60, 0.12, seed=seed)
    opt = brute_force(f, 4).value
    base = greedy(f, 4)
    assert E * opt <= base.value <= opt + 1e-9
    assert threshold_greedy(f, 4, 0.1).value >= (E - 0.1) * opt
    assert upper_bound(f, base.selected, 4) >= opt - 1e-9
    mean = np.mean([stochastic_greedy(f, 4, 0.1, s).value for s in range(20)])
    assert mean >= (E - 0.1) * opt


def test_lazy_greedy_equals_greedy_with_fewer_queries():
    f = random_coverage(300, 500, 0.02, seed=7)
    a, b = greedy(f, 25), lazy_greedy(f, 25)
    assert a.selected == b.selected
    assert b.queries < a.queries / 4


def test_stochastic_greedy_query_budget():
    f = random_coverage(400, 500, 0.02, seed=8)
    result = stochastic_greedy(f, 40, eps=0.1, seed=1)
    assert result.queries <= 40 * int(np.ceil(10 * np.log(10)))
    assert result.value >= 0.9 * lazy_greedy(f, 40).value


@pytest.mark.parametrize("seed", range(4))
def test_matroid_greedy_and_continuous_greedy(seed):
    f = random_coverage(10, 40, 0.15, seed=seed)
    matroid = PartitionMatroid([i % 3 for i in range(10)], [2, 1, 1])
    opt = brute_force(f, 4, matroid).value
    discrete = matroid_greedy(f, matroid)
    assert matroid.is_independent(discrete.selected)
    assert discrete.value >= 0.5 * opt
    x = continuous_greedy(f, matroid, steps=30)
    assert f.multilinear(x) >= (E - 0.02) * opt
    rounded = pipage_round(f, matroid, x)
    assert matroid.is_independent(rounded)
    assert f.value(rounded) >= f.multilinear(x) - 1e-9


def test_gradient_is_nonnegative_for_monotone_functions():
    f = random_coverage(8, 30, 0.2, seed=4)
    assert np.all(gradient(f, np.full(8, 0.4)) >= -1e-9)


def test_graphic_matroid_greedy_finds_maximum_spanning_forest():
    edges = [(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)]
    weights = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    matroid = GraphicMatroid(4, edges)
    modular = Coverage(np.eye(5, dtype=bool), weights)
    assert sorted(matroid_greedy(modular, matroid).selected) == [0, 1, 3]
    assert sorted(matroid.max_weight_basis(weights)) == [0, 1, 3]
    assert not matroid.is_independent([0, 1, 2])


@pytest.mark.parametrize("seed", range(4))
def test_knapsack_guarantees(seed):
    f = random_coverage(10, 40, 0.15, seed=seed)
    costs = np.random.default_rng(seed).integers(1, 8, 10).astype(float)
    opt = max(f.value(s) for s in all_subsets(10) if costs[list(s)].sum() <= 12)
    plain = knapsack_greedy(f, costs, 12)
    enumerated = knapsack_greedy(f, costs, 12, seed_size=3)
    for result, ratio in ((plain, 1 - np.exp(-0.5)), (enumerated, E)):
        assert costs[result.selected].sum() <= 12
        assert ratio * opt <= result.value <= opt + 1e-9


def test_knapsack_best_singleton_rescues_ratio_rule():
    f = Coverage(np.eye(2, dtype=bool), np.array([2.0, 10.0]))
    assert knapsack_greedy(f, [1.0, 10.0], 10.0).selected == [1]


@pytest.mark.parametrize("seed", range(4))
def test_nonmonotone_algorithms(seed):
    f = random_graph_cut(10, 0.5, seed=seed)
    opt = brute_force(f, 10).value
    assert double_greedy(f, randomized=False).value >= opt / 3
    assert np.mean([double_greedy(f, seed=s).value for s in range(20)]) >= opt / 2
    assert local_search(f).value >= (1 / 3 - 0.01) * opt
    opt3 = brute_force(f, 3).value
    runs = [random_greedy(f, 3, seed=s) for s in range(30)]
    assert all(len(r.selected) <= 3 for r in runs)
    assert np.mean([r.value for r in runs]) >= opt3 / np.e


@pytest.mark.parametrize("seed", range(4))
def test_sieve_streaming_guarantee_in_any_order(seed):
    f = random_coverage(14, 60, 0.1, seed=seed)
    opt = brute_force(f, 4).value
    order = np.random.default_rng(seed).permutation(14)
    result, peak = sieve_streaming(f, 4, order, eps=0.1)
    assert len(result.selected) <= 4
    assert result.value == pytest.approx(f.value(result.selected))
    assert result.value >= (0.5 - 0.1) * opt
    assert peak > 0


def test_greedi_single_machine_is_greedy():
    f = random_coverage(60, 100, 0.05, seed=2)
    central = greedy(f, 8)
    assert greedi(f, 8, machines=1).value == pytest.approx(central.value)
    assert greedi(f, 8, machines=4).value >= 0.8 * central.value


def test_curvature_and_uniform_matroid():
    modular = Coverage(np.eye(4, dtype=bool), np.arange(1.0, 5.0))
    redundant = Coverage(np.ones((3, 2), dtype=bool))
    assert total_curvature(modular) == pytest.approx(0.0)
    assert total_curvature(redundant) == pytest.approx(1.0)
    assert matroid_greedy(modular, UniformMatroid(4, 2)).value == pytest.approx(7.0)


@pytest.mark.parametrize("call", [
    lambda f: stochastic_greedy(f, 2, eps=0.0),
    lambda f: knapsack_greedy(f, [0.0] * 5, 1.0),
    lambda f: greedi(f, 2, machines=0),
    lambda f: GraphCut(np.triu(np.ones((3, 3)))),
])
def test_invalid_arguments_raise(call):
    with pytest.raises(ValueError):
        call(random_coverage(5, 10, 0.3))

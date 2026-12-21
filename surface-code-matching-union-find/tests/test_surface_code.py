import itertools

import numpy as np
import pytest

from surface_code import (
    MatchingDecoder,
    MaximumLikelihoodDecoder,
    RotatedSurfaceCode,
    UnionFindDecoder,
    code_capacity_graph,
    estimate_logical_error,
    fit_threshold,
    max_weight_matching,
    phenomenological_graph,
    wilson_interval,
)


def brute_force_matching(n, weights):
    def best(free):
        if not free:
            return 0
        first, rest = free[0], free[1:]
        value = best(rest)
        for other in rest:
            if (first, other) in weights:
                remaining = tuple(x for x in rest if x != other)
                value = max(value, weights[first, other] + best(remaining))
        return value

    return best(tuple(range(n)))


@pytest.mark.parametrize("d", [3, 5, 7])
def test_stabilisers_commute_and_logicals_are_valid(d):
    code = RotatedSurfaceCode(d)
    assert len(code.z_checks) == len(code.x_checks) == (d * d - 1) // 2
    assert not np.any((code.hz.astype(int) @ code.hx.T.astype(int)) % 2)
    assert not np.any((code.hx.astype(int) @ code.logical_z.astype(int)) % 2)
    assert not np.any(code.syndrome(code.logical_x))
    assert code.is_logical_flip(code.logical_x)


def test_invalid_distance_rejected():
    with pytest.raises(ValueError):
        RotatedSurfaceCode(4)


def test_graph_sampling_agrees_with_parity_check_matrix():
    code = RotatedSurfaceCode(5)
    graph = code_capacity_graph(code, 0.2)
    faults = np.random.default_rng(1).random((50, code.n_qubits)) < 0.2
    detectors = graph.detectors_of(faults)
    for f, det, flip in zip(faults, detectors, graph.logical_of(faults)):
        assert np.array_equal(det, code.syndrome(f))
        assert bool(flip) == code.is_logical_flip(f)


@pytest.mark.parametrize("density", [0.3, 0.7, 1.0])
def test_blossom_matches_brute_force(density):
    rng = np.random.default_rng(int(density * 100))
    for _ in range(250):
        n = int(rng.integers(2, 11))
        high = int(rng.choice([4, 30, 1000]))
        weights = {
            (i, j): int(rng.integers(1, high))
            for i, j in itertools.combinations(range(n), 2)
            if rng.random() < density
        }
        pairs = max_weight_matching(n, weights)
        used = [v for pair in pairs for v in pair]
        assert len(used) == len(set(used))
        assert sum(weights[pair] for pair in pairs) == brute_force_matching(n, weights)


def test_blossom_rejects_bad_input():
    with pytest.raises(ValueError):
        max_weight_matching(2, {(0, 0): 1})
    with pytest.raises(ValueError):
        max_weight_matching(2, {(0, 1): 0})


@pytest.mark.parametrize("decoder_type", [MatchingDecoder, UnionFindDecoder])
@pytest.mark.parametrize("d", [3, 5, 7])
def test_all_errors_below_half_distance_are_corrected(decoder_type, d):
    graph = code_capacity_graph(RotatedSurfaceCode(d), 0.05)
    decoder = decoder_type(graph)
    for weight in range((d - 1) // 2 + 1):
        for support in itertools.combinations(range(d * d), weight):
            faults = np.zeros(d * d, dtype=bool)
            faults[list(support)] = True
            predicted = decoder.decode(graph.detectors_of(faults))
            assert predicted == bool(graph.logical_of(faults)), support


@pytest.mark.parametrize("builder", [code_capacity_graph, phenomenological_graph])
def test_union_find_correction_reproduces_syndrome(builder):
    graph = builder(RotatedSurfaceCode(5), 0.08)
    decoder = UnionFindDecoder(graph)
    syndromes, _ = graph.sample(np.random.default_rng(3), 300)
    for syndrome in syndromes:
        chosen = np.zeros(len(graph.edges), dtype=bool)
        chosen[decoder.correction(syndrome)] = True
        assert np.array_equal(graph.detectors_of(chosen), syndrome)


def test_matching_weight_never_exceeds_true_error_weight():
    graph = phenomenological_graph(RotatedSurfaceCode(5), 0.04)
    decoder = MatchingDecoder(graph)
    rng = np.random.default_rng(11)
    weight = graph.edges[0].weight
    for _ in range(200):
        faults = rng.random(len(graph.edges)) < 0.04
        found = decoder.solution_weight(graph.detectors_of(faults))
        assert found <= faults.sum() * weight + 0.05


def test_matching_is_minimum_weight_by_exhaustion():
    graph = code_capacity_graph(RotatedSurfaceCode(3), 0.1)
    patterns = np.array(list(itertools.product([0, 1], repeat=9)), dtype=bool)
    syndromes = graph.detectors_of(patterns)
    decoder = MatchingDecoder(graph)
    for syndrome in np.unique(syndromes, axis=0):
        minimum = patterns[(syndromes == syndrome).all(axis=1)].sum(axis=1).min()
        expected = minimum * graph.edges[0].weight
        assert decoder.solution_weight(syndrome) == pytest.approx(expected, abs=0.01)


def test_maximum_likelihood_table_matches_enumeration():
    graph = code_capacity_graph(RotatedSurfaceCode(3), 0.13)
    patterns = np.array(list(itertools.product([0, 1], repeat=9)), dtype=bool)
    probs = np.prod(np.where(patterns, 0.13, 0.87), axis=1)
    table = np.zeros((2, 16))
    index = graph.detectors_of(patterns) @ (1 << np.arange(4))
    np.add.at(table, (graph.logical_of(patterns).astype(int), index), probs)
    assert np.allclose(MaximumLikelihoodDecoder(graph).table, table)


def test_maximum_likelihood_is_optimal():
    graph = code_capacity_graph(RotatedSurfaceCode(5), 0.1)
    ml = MaximumLikelihoodDecoder(graph)
    best = ml.logical_error_rate()
    assert ml.failure_rate_of(ml) == pytest.approx(best)
    for decoder in (MatchingDecoder(graph), UnionFindDecoder(graph)):
        assert ml.failure_rate_of(decoder) >= best - 1e-12


def test_monte_carlo_agrees_with_exact_rate():
    graph = code_capacity_graph(RotatedSurfaceCode(3), 0.1)
    decoder = MatchingDecoder(graph)
    exact = MaximumLikelihoodDecoder(graph).failure_rate_of(decoder)
    low, high = estimate_logical_error(graph, decoder, 8000, seed=5).interval
    assert low - 0.005 < exact < high + 0.005


def test_distance_suppresses_errors_below_threshold():
    rates = []
    for d in (3, 7):
        graph = code_capacity_graph(RotatedSurfaceCode(d), 0.04)
        rates.append(estimate_logical_error(graph, MatchingDecoder(graph), 4000, seed=2).rate)
    assert rates[1] < 0.6 * rates[0]


def test_phenomenological_graph_shape():
    graph = phenomenological_graph(RotatedSurfaceCode(3), 0.01, rounds=4)
    assert graph.n_detectors == 4 * 5
    assert len(graph.edges) == 4 * (9 + 4)


def test_threshold_fit_recovers_synthetic_parameters():
    d = np.repeat([5.0, 9.0, 13.0], 7)
    p = np.tile(np.linspace(0.08, 0.12, 7), 3)
    x = (p - 0.103) * d ** (1 / 1.5)
    fit = fit_threshold(d, p, 0.2 + 1.8 * x + 3.0 * x * x)
    assert fit.threshold == pytest.approx(0.103, abs=5e-4)
    assert fit.nu == pytest.approx(1.5, abs=0.05)


def test_wilson_interval_bounds():
    low, high = wilson_interval(0, 100)
    assert low == 0.0 and 0 < high < 0.05
    with pytest.raises(ValueError):
        wilson_interval(2, 1)

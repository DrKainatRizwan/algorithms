import numpy as np
import pytest

from conic_relax import (brute_force_maxcut, complete_graph, cut_value, cycle_graph,
                         goemans_williamson, local_search, maxcut_sdp, mixing_method,
                         random_graph, triangle_cutting_planes)


def test_five_cycle_has_known_relaxation_value():
    x, bound = maxcut_sdp(cycle_graph(5))
    assert bound == pytest.approx(2.5 * (1 + np.cos(np.pi / 5)), abs=1e-5)
    np.testing.assert_allclose(np.diag(x), 1.0, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bound_and_rounding_bracket_the_optimum(seed):
    graph = random_graph(14, 0.5, seed=seed, weighted=True)
    optimum, side = brute_force_maxcut(graph)
    res = goemans_williamson(graph, rounds=200, seed=seed)
    assert cut_value(graph, side) == pytest.approx(optimum)
    assert res.value <= optimum + 1e-9 <= res.upper_bound + 1e-6
    assert res.value >= 0.8785 * optimum
    assert cut_value(graph, res.side) == pytest.approx(res.value)


def test_mixing_method_matches_interior_point():
    graph = random_graph(30, 0.3, seed=4)
    _, bound = maxcut_sdp(graph)
    low_rank = mixing_method(graph, max_sweeps=3000, tol=1e-12)
    assert low_rank.objective == pytest.approx(bound, rel=1e-4)
    assert low_rank.upper_bound >= bound - 1e-5
    np.testing.assert_allclose(np.linalg.norm(low_rank.vectors, axis=1), 1.0)


def test_triangle_cuts_close_the_gap_on_k5_and_c5():
    for graph, optimum in ((complete_graph(5), 6.0), (cycle_graph(5), 4.0)):
        _, bounds = triangle_cutting_planes(graph)
        assert bounds == sorted(bounds, reverse=True)
        assert optimum - 1e-6 <= bounds[-1]
    assert triangle_cutting_planes(cycle_graph(5))[1][-1] == pytest.approx(4.0, abs=1e-4)


def test_local_search_reaches_a_local_optimum():
    graph = random_graph(20, 0.4, seed=7, weighted=True)
    side = local_search(graph, np.ones(20))
    value = cut_value(graph, side)
    for v in range(20):
        flipped = side.copy()
        flipped[v] *= -1
        assert cut_value(graph, flipped) <= value + 1e-9
    assert value >= graph.weights.sum() / 4

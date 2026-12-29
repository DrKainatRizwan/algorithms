from itertools import combinations

import numpy as np
import pytest

from conic_relax import (cycle_graph, independence_number, is_sos, lovasz_theta,
                         minimize_polynomial, paley_graph, petersen_graph, random_graph,
                         strong_product)
from conic_relax.sos import evaluate

MOTZKIN = {(4, 2): 1.0, (2, 4): 1.0, (2, 2): -3.0, (0, 0): 1.0}


@pytest.mark.parametrize("n", [5, 7, 9])
def test_theta_of_odd_cycles(n):
    c = np.cos(np.pi / n)
    assert lovasz_theta(cycle_graph(n)).value == pytest.approx(n * c / (1 + c), abs=1e-5)


def test_theta_of_classic_graphs():
    assert lovasz_theta(petersen_graph()).value == pytest.approx(4.0, abs=1e-5)
    assert lovasz_theta(paley_graph(13)).value == pytest.approx(np.sqrt(13), abs=1e-5)


def test_shannon_capacity_of_pentagon():
    square = strong_product(cycle_graph(5), cycle_graph(5))
    assert len(independence_number(square)) == 5
    assert lovasz_theta(square).value == pytest.approx(5.0, abs=1e-4)


def test_sandwich_ordering_and_exact_independent_set():
    graph = random_graph(12, 0.4, seed=3)
    chosen = independence_number(graph)
    assert all(graph.weights[i, j] == 0 for i, j in combinations(chosen, 2))
    exhaustive = max(k for k in range(1, 13) for s in combinations(range(12), k)
                     if all(graph.weights[i, j] == 0 for i, j in combinations(s, 2)))
    assert len(chosen) == exhaustive
    plain = lovasz_theta(graph).value
    tight = lovasz_theta(graph, schrijver=True).value
    assert exhaustive - 1e-5 <= tight <= plain + 1e-5


def test_univariate_global_minimum_and_minimiser():
    # (x - 2)^2 (x + 1)^2 + x has a unique global minimum near x = -1.
    poly = {(4,): 1.0, (3,): -2.0, (2,): -3.0, (1,): 5.0, (0,): 4.0}
    res = minimize_polynomial(poly, 1)
    grid = np.linspace(-4, 4, 80001)
    values = grid**4 - 2 * grid**3 - 3 * grid**2 + 5 * grid + 4
    assert res.lower_bound == pytest.approx(values.min(), abs=1e-5)
    assert res.minimizer[0] == pytest.approx(grid[values.argmin()], abs=1e-3)
    assert res.moment_rank == 1


def test_constrained_minimisation_on_the_disc():
    poly = {(1, 0): 1.0, (0, 1): 1.0}
    disc = {(0, 0): 1.0, (2, 0): -1.0, (0, 2): -1.0}
    res = minimize_polynomial(poly, 2, constraints=[disc])
    assert res.lower_bound == pytest.approx(-np.sqrt(2), abs=1e-5)
    np.testing.assert_allclose(res.minimizer, [-np.sqrt(0.5)] * 2, atol=1e-4)
    assert evaluate(poly, res.minimizer) == pytest.approx(res.lower_bound, abs=1e-4)


def test_motzkin_is_nonnegative_but_not_sos():
    rng = np.random.default_rng(0)
    assert min(evaluate(MOTZKIN, p) for p in rng.uniform(-2, 2, (500, 2))) >= 0
    verdict, margin = is_sos(MOTZKIN, 2)
    assert not verdict and margin < -1e-4


def test_explicit_square_is_recognised():
    # (x^2 - y)^2 + (x + 1)^2
    poly = {(4, 0): 1.0, (2, 1): -2.0, (0, 2): 1.0, (2, 0): 1.0, (1, 0): 2.0, (0, 0): 1.0}
    assert is_sos(poly, 2)[0]
    assert not is_sos({(3,): 1.0}, 1)[0]

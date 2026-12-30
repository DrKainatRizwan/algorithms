import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantum_walk_search import *  # noqa: E402,F403
from quantum_walk_search.analysis import total_variation  # noqa: E402
from quantum_walk_search.classical import evolve_distribution  # noqa: E402
from quantum_walk_search.szegedy import quantum_hitting_time  # noqa: E402


def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    return v / np.linalg.norm(v)


def test_graph_structure_and_matvec():
    g = torus_graph((4, 5))
    assert np.all(g.degrees == 4)
    assert np.array_equal(g.heads[g.reverse], g.tails)
    x = random_state(g.n)
    assert np.allclose(g.adjacency_matvec(x), g.adjacency() @ x)
    with pytest.raises(ValueError):
        Graph.from_edges(3, [(1, 1)])


def test_classical_hitting_times_match_closed_forms():
    n = 12
    h = hitting_times(transition_matrix(cycle_graph(n)), [0])
    k = np.arange(n)
    assert np.allclose(h, k * (n - k))
    assert np.allclose(hitting_times(transition_matrix(complete_graph(9)), [2])[0], 8)
    assert spectral_gap(transition_matrix(hypercube_graph(4))) == pytest.approx(2 / 4)


def test_line_walk_spreads_ballistically():
    walk = LineWalk(200).step(200)
    assert walk.probabilities().sum() == pytest.approx(1.0)
    assert walk.std() / 200 == pytest.approx(np.sqrt(1 - 1 / np.sqrt(2)), abs=0.01)
    assert np.allclose(walk.probabilities(), walk.probabilities()[::-1])
    with pytest.raises(ValueError):
        walk.step()


def test_coined_walk_is_unitary():
    g = Graph.from_edges(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])
    u = CoinedWalk(g, marked=[3]).unitary()
    assert np.allclose(u.conj().T @ u, np.eye(g.num_arcs))
    f = dft_coin(5)
    assert np.allclose(f.conj().T @ f, np.eye(5))


def test_unmarked_uniform_state_is_stationary():
    walk = CoinedWalk(torus_graph((5, 5)))
    s = walk.uniform_state()
    assert np.allclose(walk.step(s), s)


def test_hypercube_search_finds_marked_vertex():
    g = hypercube_graph(8)
    t, p = CoinedWalk(g, marked=[37]).first_peak(100)
    assert p > 0.35
    assert abs(t - np.pi / 2 * np.sqrt(g.n / 2)) <= 5


def test_coined_limiting_distribution_matches_time_average():
    walk = CoinedWalk(cycle_graph(5), marked=[0])
    state = walk.uniform_state()
    limit = walk.limiting_distribution(state)
    total = np.zeros(5)
    for _ in range(6000):
        total += walk.vertex_probabilities(state)
        state = walk.step(state)
    assert limit.sum() == pytest.approx(1.0)
    assert total_variation(limit, total / 6000) < 5e-3


def test_lanczos_matches_eigendecomposition():
    g = torus_graph((5, 6))
    search = SpatialSearch(g, marked=7, gamma=0.3)
    h = -0.3 * g.adjacency()
    h[7, 7] -= 1.0
    v = random_state(g.n, 3)
    for t in (0.5, 25.0, -4.0):
        assert np.allclose(lanczos_expm(search.matvec, v, t, krylov_dim=12),
                           ContinuousWalk(h).evolve(v, t), atol=1e-7)


def test_complete_graph_search_is_optimal():
    n = 100
    search = SpatialSearch(complete_graph(n), marked=4, gamma=1 / n)
    p = search.success_curve(np.array([np.pi / 2 * np.sqrt(n)]))[0]
    assert p == pytest.approx(1.0, abs=1e-6)


def test_critical_gamma_and_hypercube_search():
    g = hypercube_graph(8)
    gamma = hypercube_critical_gamma(8)
    assert gamma == pytest.approx(laplacian_critical_gamma(g))
    times = np.linspace(0, 40, 81)
    tuned = SpatialSearch(g, 0, gamma).success_curve(times).max()
    detuned = SpatialSearch(g, 0, 3 * gamma).success_curve(times).max()
    assert tuned > 0.6 > 0.1 > detuned


def test_hypercube_perfect_state_transfer():
    g = hypercube_graph(5)
    start = np.zeros(g.n)
    start[0] = 1.0
    out = ContinuousWalk(g.adjacency()).evolve(start, np.pi / 2)
    assert abs(out[g.n - 1]) == pytest.approx(1.0)


def test_continuous_limiting_matrix_is_doubly_stochastic():
    m = ContinuousWalk(cycle_graph(7).adjacency()).limiting_matrix()
    assert np.allclose(m.sum(axis=0), 1) and np.allclose(m.sum(axis=1), 1)
    assert np.allclose(m, m.T)


def test_szegedy_spectrum_and_stationary_state():
    g = Graph.from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)])
    p = transition_matrix(g)
    walk = SzegedyWalk(p)
    w = walk.operator()
    assert np.allclose(w.T @ w, np.eye(25))
    spectrum = np.linalg.eigvals(w)
    for phase in walk.predicted_phases():
        assert np.min(np.abs(spectrum - np.exp(1j * phase))) < 1e-6
    start = walk.initial_state(stationary_distribution(p))
    assert np.allclose(walk.step(start), start)


def test_szegedy_hitting_time_beats_classical():
    ratios = []
    for n in (16, 64):
        p = transition_matrix(cycle_graph(n))
        ratios.append(mean_hitting_time(p, [0]) / quantum_hitting_time(p, [0]))
    assert ratios[0] > 1 and ratios[1] > 2 * ratios[0]
    with pytest.raises(ValueError):
        quantum_hitting_time(transition_matrix(path_graph(4)), [0])


def test_decoherence_limits():
    n, steps = 21, 8
    classical = evolve_distribution(transition_matrix(cycle_graph(n)), np.eye(n)[0], steps)
    assert np.allclose(decoherent_cycle_walk(n, steps, 1.0), classical)
    coherent = decoherent_cycle_walk(n, steps, 0.0)
    line = LineWalk(steps).step(steps)
    wrapped = np.zeros(n)
    np.add.at(wrapped, line.positions % n, line.probabilities())
    assert np.allclose(coherent, wrapped)


def test_power_law_and_restart_cost():
    k, c = fit_power_law([10, 100, 1000], [3 * s**0.5 for s in (10, 100, 1000)])
    assert (k, c) == (pytest.approx(0.5), pytest.approx(3.0))
    assert restart_cost(np.array([0.01, 0.02, 0.9, 0.91])) == (2, pytest.approx(3 / 0.9))

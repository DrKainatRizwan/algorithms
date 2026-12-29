import numpy as np
import pytest

from shadow_tomography import (
    compressed_sensing,
    fidelity,
    ghz_state,
    linear_inversion,
    mle_accelerated,
    mle_iterative,
    pauli_expectations,
    pauli_matrix,
    project_to_density,
    random_density_matrix,
    simulate_tomography,
    trace_distance,
    w_state,
)
from shadow_tomography.estimators import bootstrap_fidelity, project_simplex
from shadow_tomography.states import partial_trace, projector


def assert_density(rho):
    assert np.allclose(rho, rho.conj().T)
    assert np.trace(rho).real == pytest.approx(1.0)
    assert np.linalg.eigvalsh(rho).min() > -1e-10


def test_partial_trace_of_ghz_is_classical_mixture():
    reduced = partial_trace(projector(ghz_state(3)), [0, 2])
    assert np.allclose(reduced, np.diag([0.5, 0, 0, 0.5]))


def test_partial_trace_keeps_the_right_qubit():
    zero, one = np.diag([1.0, 0]), np.diag([0, 1.0])
    rho = np.kron(zero, one).astype(complex)
    assert np.allclose(partial_trace(rho, [1]), one)


def test_fidelity_and_trace_distance_extremes():
    a, b = projector([1, 0]), projector([0, 1])
    assert fidelity(a, a) == pytest.approx(1.0)
    assert fidelity(a, b) == pytest.approx(0.0, abs=1e-12)
    assert trace_distance(a, b) == pytest.approx(1.0)


def test_exact_statistics_invert_exactly():
    rho = random_density_matrix(2, 3, np.random.default_rng(1))
    data = simulate_tomography(rho, 100)
    assert np.allclose(linear_inversion(data), rho, atol=1e-10)
    assert pauli_expectations(data)["XY"] == pytest.approx(
        np.trace(pauli_matrix("XY") @ rho).real
    )


def test_simplex_projection():
    p = project_simplex(np.array([0.8, 0.6, -0.4]))
    assert p == pytest.approx([0.6, 0.4, 0.0])


def test_projection_restores_physicality():
    rho = projector(w_state(2))
    data = simulate_tomography(rho, 50, np.random.default_rng(2))
    raw = linear_inversion(data)
    assert np.linalg.eigvalsh(raw).min() < 0
    physical = project_to_density(raw)
    assert_density(physical)
    # Projection onto a convex set containing the truth cannot increase error.
    assert np.linalg.norm(physical - rho) <= np.linalg.norm(raw - rho) + 1e-12


@pytest.mark.parametrize("solver", [mle_iterative, mle_accelerated])
def test_mle_is_monotone_and_physical(solver):
    rho = random_density_matrix(2, 1, np.random.default_rng(3))
    data = simulate_tomography(rho, 300, np.random.default_rng(4))
    result = solver(data, tol=1e-4)
    assert result.converged
    assert_density(result.rho)
    assert np.all(np.diff(result.history) >= -1e-9)
    # A maximiser can be no less likely than the state that produced the data.
    model = simulate_tomography(rho, 1).frequencies().ravel() / len(data.settings)
    weights = data.counts.ravel() / data.total_shots
    truth = np.sum(weights[weights > 0] * np.log(model[weights > 0]))
    assert result.history[-1] >= truth - 1e-4


def test_mle_error_vanishes_with_more_shots():
    rho = random_density_matrix(2, 1, np.random.default_rng(3))
    errors = []
    for shots in (100, 100_000):
        data = simulate_tomography(rho, shots, np.random.default_rng(4))
        errors.append(1 - fidelity(mle_accelerated(data).rho, rho))
    assert errors[1] < 0.01
    assert errors[1] < errors[0] / 4


def test_mle_solvers_agree():
    rho = random_density_matrix(2, 2, np.random.default_rng(5))
    data = simulate_tomography(rho, 200, np.random.default_rng(6))
    a = mle_iterative(data, max_iter=5000, tol=1e-6)
    b = mle_accelerated(data, max_iter=5000, tol=1e-6)
    assert a.history[-1] == pytest.approx(b.history[-1], abs=1e-5)
    assert trace_distance(a.rho, b.rho) < 0.02


def test_compressed_sensing_recovers_pure_state_from_partial_paulis():
    rho = projector(ghz_state(3))
    full = pauli_expectations(simulate_tomography(rho, 10))
    labels = list(full)
    chosen = np.random.default_rng(7).choice(len(labels), size=44, replace=False)
    subset = {labels[i]: full[labels[i]] for i in chosen}
    estimate = compressed_sensing(subset, tau=1e-4, max_iter=3000)
    assert_density(estimate)
    assert fidelity(estimate, rho) > 0.99


def test_bootstrap_spread_shrinks_with_shots():
    rho = random_density_matrix(2, 4, np.random.default_rng(8))
    spreads = []
    for shots in (100, 10000):
        data = simulate_tomography(rho, shots, np.random.default_rng(9))
        values = bootstrap_fidelity(data, rho, 30, np.random.default_rng(10))
        spreads.append(values.std())
    assert spreads[1] < spreads[0]

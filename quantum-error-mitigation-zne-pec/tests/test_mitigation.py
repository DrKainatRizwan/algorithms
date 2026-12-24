import numpy as np
import pytest

from error_mitigation import (
    Circuit, NoiseModel, Observable, ProbabilisticErrorCanceller, ReadoutModel,
    bayesian_unfold, calibrate, clifford_data_regression, expectation,
    exponential_fit, fold_gates, ideal_expectation, inverse_quasiprobability,
    invert, is_clifford, near_clifford_circuit, parity_operator, polynomial_fit,
    project_to_simplex, random_circuit, richardson, richardson_weights,
    sampled_expectation, simulate, symmetry_verify, tfim_circuit,
    virtual_distillation, zero_noise_extrapolate,
)
from error_mitigation.pec import depolarizing_probabilities

NOISE = NoiseModel(p1=0.003, p2=0.015)


@pytest.fixture(scope="module")
def problem():
    circuit = tfim_circuit(3, 3)
    observable = Observable.average(3, "X")
    ideal = ideal_expectation(circuit, observable)
    noisy = expectation(simulate(circuit, NOISE), observable)
    return circuit, observable, ideal, noisy


def test_noiseless_density_matrix_matches_statevector():
    circuit = random_circuit(4, 4, seed=3)
    observable = Observable({"ZIII": 0.7, "XXII": -0.4, "IYZX": 1.1})
    rho = simulate(circuit)
    assert np.isclose(expectation(rho, observable), ideal_expectation(circuit, observable))
    assert np.isclose(np.real(np.trace(rho @ rho)), 1.0)


def test_noisy_state_is_physical():
    rho = simulate(random_circuit(3, 5, seed=1), NoiseModel(0.02, 0.05, damping=0.03))
    assert np.isclose(np.trace(rho).real, 1.0)
    assert np.allclose(rho, rho.conj().T)
    assert np.linalg.eigvalsh(rho).min() > -1e-12


def test_single_qubit_depolarizing_shrinks_bloch_vector():
    circuit = Circuit(1).add("X", 0)
    rho = simulate(circuit, NoiseModel(p1=0.2))
    assert np.isclose(expectation(rho, Observable({"Z": 1.0})), -0.8)


def test_inverse_circuit_restores_ground_state():
    circuit = random_circuit(3, 4, seed=5)
    circuit.add("S", 0).add("CZ", 0, 2)
    echo = Circuit(3, circuit.gates + circuit.inverse().gates)
    assert np.isclose(simulate(echo)[0, 0].real, 1.0)


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0, 3.0, 4.2])
def test_folding_scales_length_and_preserves_action(scale):
    circuit = tfim_circuit(3, 2)
    observable = Observable.average(3, "X")
    for seed in (None, 7):
        folded = fold_gates(circuit, scale, seed)
        assert abs(len(folded) / len(circuit) - scale) <= 1.0 / len(circuit) + 1e-12
        assert np.isclose(ideal_expectation(folded, observable),
                          ideal_expectation(circuit, observable))


def test_richardson_is_exact_for_polynomials():
    scales = [1.0, 2.0, 3.5]
    values = [0.9 - 0.2 * s + 0.03 * s * s for s in scales]
    assert np.isclose(richardson(scales, values), 0.9)
    assert np.isclose(richardson_weights(scales).sum(), 1.0)
    assert np.isclose(polynomial_fit(scales, values, degree=2), 0.9)


def test_exponential_fit_recovers_parameters():
    scales = np.array([1.0, 2.0, 3.0, 5.0])
    values = 0.1 + 0.7 * np.exp(-0.35 * scales)
    assert np.isclose(exponential_fit(scales, values, asymptote=0.1), 0.8)
    assert np.isclose(exponential_fit(scales, values), 0.8, atol=1e-4)
    with pytest.raises(ValueError):
        exponential_fit(scales, values - 0.3, asymptote=0.0)


def test_zne_reduces_error(problem):
    circuit, observable, ideal, noisy = problem
    result = zero_noise_extrapolate(
        circuit, lambda c: expectation(simulate(c, NOISE), observable)
    )
    assert np.isclose(result.noisy_values[0], noisy)
    assert abs(result.value - ideal) < 0.2 * abs(noisy - ideal)


@pytest.mark.parametrize("k,p", [(1, 0.1), (2, 0.07)])
def test_depolarizing_inverse_has_known_one_norm(k, p):
    quasi = inverse_quasiprobability(depolarizing_probabilities(p, k))
    assert np.isclose(quasi.sum(), 1.0)
    assert np.isclose(np.abs(quasi).sum(), (1 + (1 - 2 / 4**k) * p) / (1 - p))


def test_pec_exact_limit_recovers_ideal(problem):
    circuit, observable, ideal, _ = problem
    canceller = ProbabilisticErrorCanceller(NOISE)
    assert np.isclose(canceller.exact(circuit, NOISE, observable), ideal)


def test_pec_monte_carlo_is_consistent(problem):
    circuit, observable, ideal, _ = problem
    canceller = ProbabilisticErrorCanceller(NOISE)
    result = canceller.estimate(circuit, NOISE, observable, samples=1500, seed=2)
    assert abs(result.value - ideal) < 4 * result.std_error
    assert result.gamma > 1.0
    assert result.distinct_circuits < 1500


def test_pec_with_wrong_noise_model_is_biased(problem):
    circuit, observable, ideal, _ = problem
    under = ProbabilisticErrorCanceller(NoiseModel(NOISE.p1 / 2, NOISE.p2 / 2))
    assert abs(under.exact(circuit, NOISE, observable) - ideal) > 0.01


def test_readout_inversion_is_exact_on_exact_probabilities():
    model = ReadoutModel((0.02, 0.05, 0.01), (0.06, 0.08, 0.03))
    truth = np.random.default_rng(0).dirichlet(np.ones(8))
    measured = model.corrupt(truth)
    assert np.isclose(measured.sum(), 1.0)
    assert np.allclose(invert(model, measured), truth)
    assert np.allclose(bayesian_unfold(model, measured, 3000), truth, atol=1e-4)


def test_calibration_and_constrained_correction():
    rng = np.random.default_rng(4)
    device = ReadoutModel((0.03,) * 3, (0.07,) * 3)
    fitted = calibrate(device, 200_000, rng)
    assert np.allclose(fitted.e0, device.e0, atol=3e-3)
    assert np.allclose(fitted.e1, device.e1, atol=3e-3)
    truth = np.zeros(8)
    truth[[0, 7]] = 0.5
    measured = device.sample(truth, 4000, rng)
    for estimate in (project_to_simplex(invert(fitted, measured)),
                     bayesian_unfold(fitted, measured)):
        assert estimate.min() >= 0 and np.isclose(estimate.sum(), 1.0)
        assert np.abs(estimate - truth).sum() < np.abs(measured - truth).sum()


def test_simplex_projection_known_values():
    assert np.allclose(project_to_simplex(np.array([0.6, 0.6, -0.2])), [0.5, 0.5, 0.0])
    point = np.array([0.2, 0.3, 0.5])
    assert np.allclose(project_to_simplex(point), point)


def test_near_clifford_keeps_requested_rotations():
    circuit = tfim_circuit(3, 3)
    reduced = near_clifford_circuit(circuit, 4, np.random.default_rng(0))
    assert len(reduced) == len(circuit)
    assert sum(not is_clifford(g) for g in reduced) == 4


def test_clifford_data_regression_reduces_error(problem):
    circuit, observable, ideal, noisy = problem
    result = clifford_data_regression(
        circuit, observable,
        lambda c: expectation(simulate(c, NOISE), observable), seed=1,
    )
    assert result.slope > 1.0
    assert abs(result.value - ideal) < 0.5 * abs(noisy - ideal)


def test_distillation_and_symmetry_reduce_error(problem):
    circuit, observable, ideal, noisy = problem
    rho = simulate(circuit, NOISE)
    verified, acceptance = symmetry_verify(rho, parity_operator(3))
    assert 0 < acceptance < 1
    assert abs(expectation(verified, observable) - ideal) < abs(noisy - ideal)
    assert abs(virtual_distillation(rho, observable, 2) - ideal) < 0.5 * abs(noisy - ideal)


def test_shot_sampling_is_unbiased():
    rho = simulate(random_circuit(2, 3, seed=9), NOISE)
    observable = Observable({"ZI": 1.0, "XX": 0.5})
    estimate = sampled_expectation(rho, observable, 400_000, np.random.default_rng(1))
    assert abs(estimate - expectation(rho, observable)) < 0.01


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        Circuit(2).add("CNOT", 0, 0)
    with pytest.raises(ValueError):
        Circuit(2).add("RX", 0)
    with pytest.raises(ValueError):
        Observable({"ZZ": 1.0, "Z": 1.0})
    with pytest.raises(ValueError):
        fold_gates(tfim_circuit(2, 1), 0.5)
    with pytest.raises(ValueError):
        richardson([1.0, 1.0], [0.1, 0.2])

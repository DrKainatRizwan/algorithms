import numpy as np
import pytest

from shadow_tomography import (
    collect_global_shadow,
    collect_pauli_shadow,
    derandomized_settings,
    estimate_from_settings,
    ghz_state,
    hit_counts,
    median_of_means,
    optimise_bias,
    pauli_matrix,
    random_density_matrix,
)
from shadow_tomography.shadows import bias_cost
from shadow_tomography.states import expectation, partial_trace, projector, purity

GHZ3 = projector(ghz_state(3))


def test_median_of_means_resists_an_outlier():
    samples = np.ones(100)
    samples[7] = 1e6
    assert median_of_means(samples, 10) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        median_of_means(samples, 0)


def test_pauli_shadow_estimates_local_observables():
    shadow = collect_pauli_shadow(GHZ3, 20000, np.random.default_rng(1))
    for label in ("ZZI", "IZZ", "XXX", "ZII"):
        exact = expectation(GHZ3, pauli_matrix(label))
        assert shadow.estimate_pauli(label, groups=5) == pytest.approx(exact, abs=0.12)


def test_shadow_reconstruction_is_consistent():
    rho = random_density_matrix(2, 2, np.random.default_rng(2))
    shadow = collect_pauli_shadow(rho, 40000, np.random.default_rng(3))
    estimate = shadow.reconstruct()
    assert np.trace(estimate).real == pytest.approx(1.0)
    assert np.linalg.norm(estimate - rho) < 0.06
    # The dense reconstruction and the fast Pauli estimator must coincide.
    assert expectation(estimate, pauli_matrix("XZ")) == pytest.approx(
        shadow.estimate_pauli("XZ")
    )


def test_purity_and_entropy_of_subsystem():
    shadow = collect_pauli_shadow(GHZ3, 3000, np.random.default_rng(4))
    exact = purity(partial_trace(GHZ3, [0]))
    assert shadow.purity([0]) == pytest.approx(exact, abs=0.05)
    assert shadow.renyi_entropy([0]) == pytest.approx(1.0, abs=0.15)


def test_global_shadow_estimates_fidelity():
    shadow = collect_global_shadow(GHZ3, 3000, np.random.default_rng(5))
    assert shadow.estimate(GHZ3, groups=5) == pytest.approx(1.0, abs=0.12)


def test_bias_optimisation_lowers_cost_and_stays_unbiased():
    terms = {"ZZI": 1.0, "IZZ": 1.0, "ZII": 0.5, "XXX": 0.2}
    bias = optimise_bias(terms)
    assert np.allclose(bias.sum(axis=1), 1)
    assert bias_cost(terms, bias) < bias_cost(terms, np.full((3, 3), 1 / 3))
    shadow = collect_pauli_shadow(GHZ3, 20000, np.random.default_rng(6), bias)
    exact = sum(c * expectation(GHZ3, pauli_matrix(p)) for p, c in terms.items())
    assert shadow.estimate_hamiltonian(terms) == pytest.approx(exact, abs=0.08)
    with pytest.raises(ValueError):
        shadow.purity([0])


def test_derandomisation_beats_random_coverage():
    observables = ["XXII", "IYYI", "IIZZ", "ZIIX", "YIYI", "IXIZ"]
    settings = derandomized_settings(observables, 30)
    rng = np.random.default_rng(7)
    random = ["".join(rng.choice(list("XYZ"), 4)) for _ in range(30)]
    assert hit_counts(settings, observables).min() > hit_counts(random, observables).min()


def test_derandomised_estimates_are_accurate():
    observables = ["ZZI", "IZZ", "XXX"]
    settings = derandomized_settings(observables, 2000)
    values = estimate_from_settings(GHZ3, settings, observables, np.random.default_rng(8))
    assert values == pytest.approx([1, 1, 1])

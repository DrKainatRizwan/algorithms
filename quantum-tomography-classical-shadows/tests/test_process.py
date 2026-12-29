import numpy as np
import pytest

from shadow_tomography import average_gate_fidelity, choi_from_kraus, process_tomography
from shadow_tomography.process import (
    amplitude_damping,
    apply_choi,
    depolarising_kraus,
    partial_trace_output,
    project_cptp,
)
from shadow_tomography.states import random_density_matrix


def test_choi_reproduces_kraus_action():
    rho = random_density_matrix(1, 2, np.random.default_rng(1))
    kraus = amplitude_damping(0.3)
    direct = sum(k @ rho @ k.conj().T for k in kraus)
    assert np.allclose(apply_choi(choi_from_kraus(kraus), rho), direct)


def test_exact_data_recovers_channel():
    kraus = amplitude_damping(0.25)
    estimate = process_tomography(kraus, shots=1)
    assert np.allclose(estimate, choi_from_kraus(kraus), atol=1e-7)


def test_projection_gives_cptp_map():
    rng = np.random.default_rng(2)
    noisy = choi_from_kraus(depolarising_kraus(0.1)) + 0.2 * rng.standard_normal((4, 4))
    fixed = project_cptp(noisy, 2)
    assert np.linalg.eigvalsh(fixed).min() > -1e-7
    assert np.allclose(partial_trace_output(fixed, 2), np.eye(2), atol=1e-7)


def test_average_gate_fidelity_of_depolarised_identity():
    choi = choi_from_kraus(depolarising_kraus(0.2))
    assert average_gate_fidelity(choi, np.eye(2)) == pytest.approx(0.9)

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mps_sim import (MPS, Circuit, StateVector, dense_hamiltonian, dmrg, fidelity, gates,
                     ghz_circuit, heisenberg_mpo, lanczos_ground, qft_circuit,
                     random_brickwork, shallow_variational, tfim_exact_energy, tfim_mpo)
from mps_sim.circuit import apply_two_qubit


def test_gates_unitary():
    for g in (gates.H, gates.T, gates.rx(0.3), gates.ry(1.1), gates.rz(2.0), gates.CNOT,
              gates.CZ, gates.SWAP, gates.cphase(0.7), gates.rzz(0.4)):
        assert gates.is_unitary(g)
    u = gates.random_two_qubit(np.random.default_rng(0))
    assert gates.is_unitary(u)


def test_product_state_amplitude_and_norm():
    m = MPS.product(5, "10110")
    assert m.amplitude("10110") == pytest.approx(1)
    assert m.amplitude("00000") == 0
    assert m.norm() == pytest.approx(1)
    assert m.max_bond_dim() == 1


def test_exact_matches_dense_random_circuit():
    rng = np.random.default_rng(1)
    c = random_brickwork(8, 6, rng)
    dense = c.run_dense().vector()
    mps = c.run_mps()  # no truncation
    assert fidelity(dense, mps.to_statevector()) == pytest.approx(1, abs=1e-10)
    assert mps.record.total_discarded < 1e-20


def test_long_range_gates_match_dense():
    rng = np.random.default_rng(2)
    c = Circuit(6)
    for q in range(6):
        c.add1(gates.ry(rng.uniform(0, 3)), q)
    c.add2(gates.random_two_qubit(rng), 0, 4)
    c.add2(gates.random_two_qubit(rng), 5, 1)  # reversed order
    c.add2(gates.CNOT, 3, 2)
    assert fidelity(c.run_dense().vector(), c.run_mps().to_statevector()) == pytest.approx(1)


def test_ghz_bond_dimension_two_and_entropy_ln2():
    n = 40
    m = ghz_circuit(n).run_mps()
    assert m.max_bond_dim() == 2
    assert m.entropy(n // 2) == pytest.approx(np.log(2))
    assert m.amplitude("0" * n) == pytest.approx(1 / np.sqrt(2))
    assert m.amplitude("1" * n) == pytest.approx(1 / np.sqrt(2))
    assert m.amplitude("0" * (n - 1) + "1") == pytest.approx(0)


def test_canonical_form_and_center_moves():
    rng = np.random.default_rng(3)
    m = MPS.random(7, 5, rng)
    assert m.is_canonical() and m.norm() == pytest.approx(1)
    v = m.to_statevector()
    for k in (6, 3, 0, 4):
        m.move_center(k)
        assert m.is_canonical()
        assert fidelity(v, m.to_statevector()) == pytest.approx(1)


def test_entropy_matches_dense():
    rng = np.random.default_rng(4)
    c = random_brickwork(8, 5, rng)
    sv, m = c.run_dense(), c.run_mps()
    for cut in range(1, 8):
        assert m.entropy(cut) == pytest.approx(sv.entropy(cut), abs=1e-9)


def test_truncation_error_decreases_with_bond_and_estimate_is_sound():
    rng = np.random.default_rng(5)
    c = random_brickwork(10, 8, rng)
    exact = c.run_dense().vector()
    fids, ests = [], []
    for chi in (2, 4, 8, 16, 32):
        m = c.run_mps(max_bond=chi)
        assert m.max_bond_dim() <= chi
        fids.append(fidelity(exact, m.to_statevector() / np.linalg.norm(m.to_statevector())))
        ests.append(m.record.fidelity_estimate)
    assert all(b >= a - 1e-9 for a, b in zip(fids, fids[1:]))
    assert fids[-1] == pytest.approx(1, abs=1e-9)
    # estimate tracks the true fidelity within a modest factor for this regime
    assert abs(fids[1] - ests[1]) < 0.35


def test_qft_matches_dft():
    n = 6
    x = np.random.default_rng(6).standard_normal(2**n) + 0j
    x /= np.linalg.norm(x)
    sv = StateVector.from_vector(x)
    for op in qft_circuit(n).ops:
        sv.apply1(op.gate, op.qubits[0]) if len(op.qubits) == 1 else sv.apply2(op.gate, *op.qubits)
    expected = np.fft.ifft(x) * np.sqrt(2**n)
    assert np.allclose(sv.vector(), expected, atol=1e-10)


def test_qft_on_mps_matches_dense():
    n = 7
    c = Circuit(n)
    for q in range(n):
        c.add1(gates.ry(0.3 * (q + 1)), q)
    for op in qft_circuit(n).ops:
        c.ops.append(op)
    assert fidelity(c.run_dense().vector(), c.run_mps().to_statevector()) == pytest.approx(1)


def test_expectation_values():
    c = ghz_circuit(6)
    m, sv = c.run_mps(), c.run_dense()
    zz = {1: gates.Z, 4: gates.Z}
    assert m.expectation(zz).real == pytest.approx(1)
    assert m.expectation({2: gates.Z}).real == pytest.approx(0, abs=1e-12)
    xs = {i: gates.X for i in range(6)}
    assert m.expectation(xs).real == pytest.approx(1)
    assert m.expectation(xs) == pytest.approx(sv.expect_pauli(xs))


def test_sampling_distribution_ghz_and_deterministic():
    m = ghz_circuit(12).run_mps()
    s1 = m.sample(400, np.random.default_rng(7))
    s2 = m.sample(400, np.random.default_rng(7))
    assert s1 == s2
    assert set(s1) <= {"0" * 12, "1" * 12}
    assert 150 < s1.count("0" * 12) < 250


def test_sampling_matches_probabilities():
    rng = np.random.default_rng(8)
    c = shallow_variational(4, 2, rng)
    probs = c.run_dense().probabilities()
    samples = c.run_mps().sample(4000, np.random.default_rng(9))
    freq = np.zeros(16)
    for s in samples:
        freq[int(s, 2)] += 1
    assert np.abs(freq / 4000 - probs).max() < 0.03


def test_from_statevector_roundtrip_and_compression():
    rng = np.random.default_rng(10)
    v = rng.standard_normal(2**8) + 1j * rng.standard_normal(2**8)
    v /= np.linalg.norm(v)
    assert fidelity(v, MPS.from_statevector(v).to_statevector()) == pytest.approx(1)
    low = MPS.from_statevector(v, max_bond=4)
    assert low.max_bond_dim() <= 4 and low.record.total_discarded > 0


def test_mpo_matches_kron_hamiltonian():
    assert np.allclose(heisenberg_mpo(6, 1.0, 0.7, 0.3).to_dense(),
                       dense_hamiltonian(6, 1, 1, 0.7, 0, 0.3))
    assert np.allclose(tfim_mpo(5, 1.0, 0.6).to_dense(), dense_hamiltonian(5, 0, 0, -1, -0.6))


def test_lanczos_matches_eigh():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((60, 60))
    a = a + a.T
    e, v = lanczos_ground(lambda x: a @ x, rng.standard_normal(60), max_iter=60)
    assert e == pytest.approx(np.linalg.eigvalsh(a)[0], abs=1e-9)
    assert np.linalg.norm(a @ v - e * v) < 1e-4  # residual ~ sqrt(eigenvalue error)


def test_dmrg_heisenberg_matches_exact_diagonalisation():
    n = 8
    exact = np.linalg.eigvalsh(dense_hamiltonian(n, 1, 1, 1))[0]
    res = dmrg(heisenberg_mpo(n), chi_max=16, sweeps=6)
    assert res.energy == pytest.approx(exact, abs=1e-8)
    assert res.mps.is_canonical()
    assert res.mps.norm() == pytest.approx(1)


def test_dmrg_tfim_matches_free_fermion_energy():
    n = 20
    res = dmrg(tfim_mpo(n, 1.0, 1.0), chi_max=24, sweeps=8)
    assert res.energy == pytest.approx(tfim_exact_energy(n, 1.0, 1.0), abs=1e-6)


def test_tfim_exact_formula_vs_dense():
    for g in (0.4, 1.0, 1.7):
        e = np.linalg.eigvalsh(dense_hamiltonian(7, 0, 0, -1, -g))[0]
        assert tfim_exact_energy(7, 1.0, g) == pytest.approx(e, abs=1e-9)


def test_dmrg_energy_monotone_in_bond_dimension():
    n = 16
    e = [dmrg(tfim_mpo(n), chi_max=c, sweeps=6).energy for c in (2, 4, 8)]
    assert e[0] > e[1] > e[2] - 1e-12
    assert e[2] >= tfim_exact_energy(n) - 1e-9  # variational bound


def test_dmrg_entropy_critical_exceeds_gapped():
    n = 24
    crit = dmrg(tfim_mpo(n, 1.0, 1.0), chi_max=24, sweeps=6).mps.entropy(n // 2)
    gapped = dmrg(tfim_mpo(n, 1.0, 3.0), chi_max=24, sweeps=6).mps.entropy(n // 2)
    assert crit > gapped > 0


def test_invalid_inputs():
    with pytest.raises(IndexError):
        Circuit(3).h(5)
    with pytest.raises(ValueError):
        Circuit(3).cnot(1, 1)
    with pytest.raises(ValueError):
        MPS.product(3, "01")
    with pytest.raises(IndexError):
        MPS.product(3).apply2(gates.CNOT, 2)

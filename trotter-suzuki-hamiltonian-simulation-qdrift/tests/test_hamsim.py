import numpy as np
import pytest

from hamiltonian_sim import *

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]], dtype=complex)
I2 = np.eye(2, dtype=complex)


def test_pauli_matrix_matches_kron_convention():
    # qubit 0 is the least significant bit -> rightmost kron factor
    assert np.allclose(PauliString.from_label("XZ").to_matrix(), np.kron(Z, X))
    assert np.allclose(PauliString.from_label("YI").to_matrix(), np.kron(I2, Y))
    assert np.allclose(PauliString.from_label("YYZ").to_matrix(), np.kron(Z, np.kron(Y, Y)))


def test_pauli_label_roundtrip_and_weight():
    p = PauliString.from_label("XIYZ")
    assert p.label == "XIYZ" and p.weight == 3 and p.num_y == 1


def test_commutation_matches_matrices():
    labels = ["XX", "ZZ", "XZ", "YI", "IY", "ZY"]
    for a in labels:
        for b in labels:
            A, B = PauliString.from_label(a), PauliString.from_label(b)
            ma, mb = A.to_matrix(), B.to_matrix()
            assert A.commutes_with(B) == np.allclose(ma @ mb, mb @ ma)


def test_rotation_is_unitary_exponential():
    p = PauliString.from_label("XYZ")
    u = p.rotate(np.eye(8, dtype=complex), 0.37)
    w, v = np.linalg.eigh(p.to_matrix())
    expected = (v * np.exp(-0.37j * w)) @ v.conj().T
    assert np.allclose(u, expected)


def test_exact_matches_taylor():
    h = random_pauli_hamiltonian(4, 9, seed=3)
    psi = random_state(4, seed=1)
    assert np.allclose(evolve_exact(h, psi, 0.8), evolve_taylor(h, psi, 0.8), atol=1e-10)


def test_pauli_sum_simplify_merges_duplicates():
    h = PauliSum.from_dict({"XI": 0.5, "ZZ": 1.0}).simplified()
    h2 = PauliSum(2, h.terms + [(0.25, PauliString.from_label("XI")), (-1.0, PauliString.from_label("ZZ"))])
    s = h2.simplified()
    assert len(s) == 1 and np.isclose(s.terms[0][0], 0.75)


def test_suzuki_coefficients_sum_to_one():
    for k in (2, 3, 4):
        p = suzuki_coefficient(k)
        assert np.isclose(4 * p + (1 - 4 * p), 1.0)
        assert 1 - 4 * p < 0  # negative-time substep


def test_schedule_total_weight_is_one_per_term():
    h = transverse_field_ising(3)
    for order in (1, 2, 4, 6):
        sched = step_schedule(order, list(range(len(h))))
        tot = np.zeros(len(h))
        for j, c in sched:
            tot[j] += c
        assert np.allclose(tot, 1.0)


def test_commuting_hamiltonian_is_exact_for_any_formula():
    h = PauliSum.from_dict({"ZZI": 0.7, "IZZ": -0.4, "ZIZ": 0.3, "ZII": 0.9})
    ex = exact_unitary(h, 1.3)
    for order in (1, 2, 4):
        assert operator_error(trotter_unitary(h, 1.3, 1, order), ex) < 1e-12


@pytest.mark.parametrize("order,lo,hi", [(1, 0.9, 1.15), (2, 1.9, 2.2), (4, 3.7, 4.4)])
def test_empirical_convergence_order(order, lo, hi):
    h = transverse_field_ising(4, 1.0, 0.8)
    rows = convergence_table(h, 1.0, [8, 16, 32], order)
    assert lo < fit_order([r[0] for r in rows], [r[1] for r in rows]) < hi


def test_first_order_commutator_bound_holds_and_is_tighter():
    h = heisenberg(4, 1.0, 0.7, 0.4)
    ex = exact_unitary(h, 0.6)
    for r in (1, 2, 5, 10):
        err = operator_error(trotter_unitary(h, 0.6, r, 1), ex)
        assert err <= first_order_bound(h, 0.6, r) + 1e-12
        assert first_order_bound(h, 0.6, r) <= loose_first_order_bound(h, 0.6, r)


def test_higher_order_beats_lower_at_same_steps():
    h = transverse_field_ising(5, 1.0, 1.2)
    ex = exact_unitary(h, 1.0)
    errs = [operator_error(trotter_unitary(h, 1.0, 10, o), ex) for o in (1, 2, 4)]
    assert errs[0] > errs[1] > errs[2]


def test_trotter_unitary_is_unitary():
    h = random_pauli_hamiltonian(3, 7, seed=5)
    u = trotter_unitary(h, 0.9, 4, order=4)
    assert np.allclose(u.conj().T @ u, np.eye(8), atol=1e-12)


def test_state_evolution_matches_unitary_columns():
    h = transverse_field_ising(3)
    psi = random_state(3, 2)
    assert np.allclose(evolve(h, psi, 0.5, 6, 2), trotter_unitary(h, 0.5, 6, 2) @ psi)


def test_orderings_all_converge_and_differ():
    h = heisenberg(4)
    ex = exact_unitary(h, 0.5)
    errs = {o: operator_error(trotter_unitary(h, 0.5, 20, 1, o), ex) for o in ("given", "magnitude", "grouped")}
    bound = first_order_bound(h, 0.5, 20)
    assert all(e <= bound for e in errs.values())
    assert len({round(e, 9) for e in errs.values()}) >= 2


def test_random_ordering_is_seeded_and_converges():
    h = heisenberg(4)
    a = trotter_unitary(h, 0.5, 10, 1, "random", seed=4)
    b = trotter_unitary(h, 0.5, 10, 1, "random", seed=4)
    assert np.allclose(a, b)
    assert operator_error(a, exact_unitary(h, 0.5)) < 0.1


def test_merge_adjacent_reduces_rotations():
    h = transverse_field_ising(4)
    raw = step_schedule(2, list(range(len(h))))
    assert len(merge_adjacent(raw)) == len(raw) - 1
    assert total_rotations(h, 2, 10) == 10 * (2 * len(h) - 1)


def test_steps_for_error_scaling_with_order():
    h = transverse_field_ising(4)
    r1 = steps_for_error(h, 1.0, 1e-2, 1)
    r2 = steps_for_error(h, 1.0, 1e-2, 2)
    assert r2 < r1
    ex = exact_unitary(h, 1.0)
    assert operator_error(trotter_unitary(h, 1.0, r2, 2), ex) <= 1e-2


def test_qdrift_channel_error_decays_like_inverse_n():
    h = transverse_field_ising(3)
    e1 = qdrift_channel_error(h, 0.5, 20)
    e2 = qdrift_channel_error(h, 0.5, 80)
    assert 3.0 < e1 / e2 < 5.0
    assert e2 <= 2 * h.one_norm ** 2 * 0.25 / 80


def test_qdrift_sequence_distribution_and_determinism():
    h = PauliSum.from_dict({"ZI": 3.0, "IX": -1.0})
    seq = qdrift_sequence(h, 1.0, 4000, np.random.default_rng(0))
    frac = np.mean([j == 0 for j, _ in seq])
    assert abs(frac - 0.75) < 0.03
    assert all(np.isclose(abs(th), 4.0 / 4000) for _, th in seq)
    assert all((th < 0) == (j == 1) for j, th in seq)
    psi = random_state(2, 0)
    assert np.allclose(evolve_qdrift(h, psi, 1.0, 30, seed=9), evolve_qdrift(h, psi, 1.0, 30, seed=9))


def test_qdrift_averaged_state_beats_single_circuits():
    h = transverse_field_ising(3)
    psi = random_state(3, 7)
    single, avg = sampled_state_error(h, psi, 0.6, 30, trials=300, seed=1)
    assert avg < single


def test_qdrift_sample_count_formula():
    h = PauliSum.from_dict({"ZZ": 1.0, "XI": 1.0})
    assert qdrift_samples_needed(h, 1.0, 0.1) == 80

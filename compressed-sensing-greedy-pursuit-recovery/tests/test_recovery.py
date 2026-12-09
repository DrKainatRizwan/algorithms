import numpy as np
import pytest

from sparse_recovery import (gaussian_matrix, bernoulli_matrix, partial_dct_matrix,
                             random_sparse_signal, relative_error, omp, cosamp,
                             subspace_pursuit, iht, normalized_iht, basis_pursuit,
                             basis_pursuit_denoise, mutual_coherence, welch_bound,
                             exact_recovery_coherence_bound, estimate_rip_constant,
                             success_rate, support_of, measure)


def problem(seed=0, m=60, n=128, k=6, fn=gaussian_matrix):
    rng = np.random.default_rng(seed)
    A = fn(m, n, rng)
    x = random_sparse_signal(n, k, rng)
    return A, x, A @ x


def test_sparse_signal_properties():
    x = random_sparse_signal(50, 7, np.random.default_rng(1))
    assert len(support_of(x)) == 7
    assert np.abs(x[x != 0]).min() >= 0.5
    with pytest.raises(ValueError):
        random_sparse_signal(5, 6, np.random.default_rng(0))


def test_matrix_shapes_and_normalisation():
    rng = np.random.default_rng(0)
    B = bernoulli_matrix(40, 80, rng)
    assert np.allclose(np.linalg.norm(B, axis=0), 1.0)
    D = partial_dct_matrix(40, 64, rng)
    assert D.shape == (40, 64)
    G = gaussian_matrix(2000, 10, rng)
    assert abs(np.linalg.norm(G[:, 0]) - 1) < 0.1


def test_measure_noise_requires_rng():
    A, x, _ = problem()
    with pytest.raises(ValueError):
        measure(A, x, noise_std=0.1)
    y = measure(A, x, 0.1, np.random.default_rng(0))
    assert not np.allclose(y, A @ x)


@pytest.mark.parametrize("seed", range(3))
def test_omp_exact_recovery(seed):
    A, x, y = problem(seed)
    r = omp(A, y, 6)
    assert relative_error(r.x, x) < 1e-8
    assert set(r.support) == set(support_of(x))


def test_omp_residual_monotone():
    A, x, y = problem(4)
    r = omp(A, y, 10, tol=0)
    assert all(b <= a + 1e-12 for a, b in zip(r.history, r.history[1:]))


def test_omp_zero_measurement():
    A, _, _ = problem()
    r = omp(A, np.zeros(A.shape[0]), 5)
    assert r.converged and not r.x.any()


@pytest.mark.parametrize("solver", [cosamp, subspace_pursuit])
def test_cosamp_and_sp_recover(solver):
    for seed in range(3):
        A, x, y = problem(seed)
        r = solver(A, y, 6)
        assert relative_error(r.x, x) < 1e-8


def test_iht_variants_recover():
    A, x, y = problem(2, m=80, k=5)
    assert relative_error(iht(A, y, 5, max_iter=3000).x, x) < 1e-4
    assert relative_error(normalized_iht(A, y, 5).x, x) < 1e-6


def test_iht_residual_nonincreasing():
    A, x, y = problem(3, m=80, k=5)
    h = iht(A, y, 5, max_iter=100).history
    assert all(b <= a + 1e-9 for a, b in zip(h, h[1:]))


def test_basis_pursuit_recovers():
    A, x, y = problem(5, m=50, n=100, k=5)
    r = basis_pursuit(A, y)
    assert relative_error(r.x, x) < 1e-5
    assert np.allclose(A @ r.x, y, atol=1e-6)


def test_lasso_shrinks_but_finds_support():
    A, x, y = problem(6, m=80, n=128, k=5)
    r = basis_pursuit_denoise(A, y, lam=1e-3)
    assert set(support_of(x)) <= set(r.support)
    assert relative_error(r.x, x) < 0.05
    big = basis_pursuit_denoise(A, y, lam=1e3)
    assert not big.x.any()


def test_noisy_recovery_error_scales_with_noise():
    rng = np.random.default_rng(0)
    A = gaussian_matrix(100, 200, rng)
    x = random_sparse_signal(200, 5, rng)
    errs = []
    for s in (0.001, 0.05):
        y = measure(A, x, s, np.random.default_rng(1))
        errs.append(relative_error(cosamp(A, y, 5).x, x))
    assert errs[0] < errs[1] < 0.2


def test_dct_matrix_recovery():
    A, x, y = problem(7, m=64, n=128, k=4, fn=partial_dct_matrix)
    assert relative_error(omp(A, y, 4).x, x) < 1e-8


def test_coherence_and_welch():
    rng = np.random.default_rng(0)
    A = gaussian_matrix(30, 90, rng)
    mu = mutual_coherence(A)
    assert welch_bound(30, 90) <= mu <= 1
    assert mutual_coherence(np.eye(5)) == 0
    assert exact_recovery_coherence_bound(0.2) == 2
    assert exact_recovery_coherence_bound(1.0) == 0


def test_rip_constant_grows_with_k():
    rng = np.random.default_rng(0)
    A = gaussian_matrix(40, 60, rng)
    d1 = estimate_rip_constant(A, 1, rng)
    d3 = estimate_rip_constant(A, 3, rng, trials=200)
    assert 0 <= d1 < d3 < 1.5


def test_success_rate_phase_behaviour():
    easy = success_rate(omp_k, gaussian_matrix, 60, 128, 3, 8, seed=1)
    hard = success_rate(omp_k, gaussian_matrix, 20, 128, 12, 8, seed=1)
    assert easy == 1.0 and hard < 0.3


def omp_k(A, y, k):
    return omp(A, y, k)


def test_determinism():
    A, x, y = problem(9)
    assert np.array_equal(cosamp(A, y, 6).x, cosamp(A, y, 6).x)

import numpy as np
import pytest

from scalable_kernels import *
from scalable_kernels.kernels import sq_dists


@pytest.fixture(scope="module")
def data():
    X, y, f = make_regression_data(400, d=4, noise=0.1, seed=1)
    return train_test_split(X, y, 0.25, seed=2)


def test_rbf_kernel_properties():
    X = np.random.default_rng(0).standard_normal((30, 3))
    K = rbf_kernel(X, gamma=0.5)
    assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1.0)
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_sq_dists_matches_naive():
    rng = np.random.default_rng(1)
    A, B = rng.standard_normal((5, 3)), rng.standard_normal((4, 3))
    naive = ((A[:, None] - B[None]) ** 2).sum(-1)
    assert np.allclose(sq_dists(A, B), naive)


def test_other_kernels_psd():
    X = np.random.default_rng(0).standard_normal((20, 3))
    for K in (laplacian_kernel(X, gamma=0.3), polynomial_kernel(X, degree=2), linear_kernel(X)):
        assert np.linalg.eigvalsh(K).min() > -1e-8


def test_median_bandwidth_positive_and_scale_invariant():
    X = np.random.default_rng(0).standard_normal((100, 3))
    g = median_bandwidth(X)
    assert g > 0
    assert np.isclose(median_bandwidth(3 * X) * 9, g, rtol=1e-9)


def test_exact_krr_interpolates_with_tiny_lambda():
    X, y, _ = make_regression_data(40, 2, noise=0.0, seed=0)
    m = KernelRidge(lam=1e-10, gamma=1.0).fit(X, y)
    assert rmse(m.predict(X), y) < 1e-3


def test_exact_krr_generalises(data):
    Xtr, Xte, ytr, yte = data
    m = KernelRidge(lam=1e-3, gamma=0.3).fit(Xtr, ytr)
    assert rmse(m.predict(Xte), yte) < 0.2


def test_loo_matches_brute_force():
    X, y, _ = make_regression_data(25, 2, noise=0.1, seed=3)
    # LOO identity holds for the un-centred model; use zero-mean targets
    y = y - y.mean()
    m = KernelRidge(lam=1e-2, gamma=0.5).fit(X, y)
    fast = m.loo_residuals(y)
    n = len(X)
    K = rbf_kernel(X, gamma=0.5)
    brute = []
    for i in range(n):
        keep = np.arange(n) != i
        # same regulariser n*lam as the full model
        a = np.linalg.solve(K[np.ix_(keep, keep)] + n * 1e-2 * np.eye(n - 1), y[keep])
        brute.append(y[i] - K[i, keep] @ a)
    assert np.allclose(fast, brute, atol=1e-8)


def test_nystrom_full_landmarks_equals_exact(data):
    Xtr, Xte, ytr, _ = data
    ex = KernelRidge(lam=1e-2, gamma=0.3).fit(Xtr, ytr)
    ny = NystromKRR(m=len(Xtr), lam=1e-2, gamma=0.3).fit(Xtr, ytr)
    assert np.allclose(ex.predict(Xte), ny.predict(Xte), atol=1e-3)


def test_nystrom_error_decreases_with_landmarks():
    X, _, _ = make_regression_data(300, 3, seed=4)
    K = rbf_kernel(X, gamma=0.3)
    errs = []
    for m in (5, 20, 80):
        idx = select_landmarks(X, m, "uniform", seed=0)
        Phi = nystrom_approximation(K[:, idx], K[np.ix_(idx, idx)])
        errs.append(np.linalg.norm(K - Phi @ Phi.T))
    assert errs[0] > errs[1] > errs[2]


def test_nystrom_approx_is_psd_underestimate():
    X, _, _ = make_regression_data(120, 3, seed=5)
    K = rbf_kernel(X, gamma=0.3)
    idx = select_landmarks(X, 25, seed=1)
    Phi = nystrom_approximation(K[:, idx], K[np.ix_(idx, idx)])
    assert np.linalg.eigvalsh(K - Phi @ Phi.T).min() > -1e-8


@pytest.mark.parametrize("method", ["uniform", "leverage", "dsquared"])
def test_landmark_methods(method):
    X, _, _ = make_regression_data(200, 3, seed=6)
    idx = select_landmarks(X, 30, method, gamma=0.3, seed=0)
    assert 1 <= len(idx) <= 30 and len(set(idx)) == len(idx)
    again = select_landmarks(X, 30, method, gamma=0.3, seed=0)
    assert np.array_equal(idx, again)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        select_landmarks(np.zeros((5, 2)), 2, "nope")


def test_ridge_leverage_scores_sum_is_effective_dimension():
    X, _, _ = make_regression_data(80, 2, seed=7)
    K = rbf_kernel(X, gamma=0.5)
    s = ridge_leverage_scores(K, 1e-2)
    assert np.all((s >= 0) & (s <= 1))
    ev = np.linalg.eigvalsh(K)
    assert np.isclose(s.sum(), np.sum(ev / (ev + 80 * 1e-2)))


def test_rff_kernel_approximation_converges():
    X = np.random.default_rng(0).standard_normal((50, 3))
    K = rbf_kernel(X, gamma=0.5)
    errs = []
    for D in (20, 200, 4000):
        Z = RandomFourierFeatures(D, 0.5, seed=1).fit(3).transform(X)
        errs.append(np.abs(Z @ Z.T - K).max())
    assert errs[2] < errs[0] and errs[2] < 0.08


def test_orthogonal_rff_lower_variance():
    X = np.random.default_rng(0).standard_normal((40, 4))
    K = rbf_kernel(X, gamma=0.5)
    def mse(orth):
        out = []
        for s in range(30):
            Z = RandomFourierFeatures(8, 0.5, orth, seed=s).fit(4).transform(X)
            out.append(np.mean((Z @ Z.T - K) ** 2))
        return np.mean(out)
    assert mse(True) < mse(False)


def test_rff_krr_generalises(data):
    Xtr, Xte, ytr, yte = data
    m = RandomFourierKRR(500, lam=1e-3, gamma=0.3, seed=0).fit(Xtr, ytr)
    assert rmse(m.predict(Xte), yte) < 0.25


def test_cg_solves_spd_system():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 30)); A = A @ A.T + 30 * np.eye(30)
    b = rng.standard_normal(30)
    x, it, hist = conjugate_gradient(lambda v: A @ v, b, tol=1e-12)
    assert np.allclose(A @ x, b, atol=1e-8) and it <= 31


def test_preconditioner_reduces_iterations_and_matches_direct():
    X, y, _ = make_regression_data(300, 3, seed=8)
    y = y - y.mean()
    K = rbf_kernel(X, gamma=0.5)
    lam = 1e-5
    a0, it0, _ = solve_krr_pcg(K, y, lam, rank=0, tol=1e-8)
    a1, it1, _ = solve_krr_pcg(K, y, lam, rank=60, tol=1e-8)
    direct = np.linalg.solve(K + 300 * lam * np.eye(300), y)
    assert it1 < it0
    assert np.allclose(a1, direct, atol=1e-4 * np.abs(direct).max())

import numpy as np
import pytest

from tensor_decomp import *


def test_unfold_fold_roundtrip():
    t = np.random.default_rng(0).standard_normal((3, 4, 5))
    for m in range(3):
        assert np.allclose(fold(unfold(t, m), m, t.shape), t)


def test_mode_product_matches_unfolding_identity():
    rng = np.random.default_rng(1)
    t = rng.standard_normal((3, 4, 5))
    u = rng.standard_normal((6, 4))
    y = mode_product(t, u, 1)
    assert y.shape == (3, 6, 5)
    assert np.allclose(unfold(y, 1), u @ unfold(t, 1))


def test_khatri_rao_columns_are_kron():
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((3, 2)), rng.standard_normal((4, 2))
    kr = khatri_rao([a, b])
    assert np.allclose(kr[:, 1], np.kron(a[:, 1], b[:, 1]))


def test_cp_unfolding_identity():
    t, w, f = random_cp_tensor((4, 5, 6), 3, seed=3)
    kr = khatri_rao([f[0], f[2]])
    assert np.allclose(unfold(t, 1), (f[1] * w) @ kr.T)


def test_cp_als_recovers_exact_low_rank():
    t, w, f = random_cp_tensor((8, 9, 10), 3, seed=4)
    res = cp_als_restarts(t, 3, n_restarts=4, n_iter=500, tol=1e-13)
    assert res.errors[-1] < 1e-6
    assert factor_match_score(w, f, res.weights, res.factors) > 0.99


def test_cp_als_error_matches_explicit_reconstruction():
    t, _, _ = random_cp_tensor((6, 7, 8), 2, seed=5)
    t = add_noise(t, 10, seed=5)
    res = cp_als(t, 2, n_iter=30, seed=1)
    assert abs(res.errors[-1] - relative_error(t, res.to_tensor())) < 1e-8


def test_cp_als_error_nonincreasing():
    t, _, _ = random_cp_tensor((6, 7, 8), 3, seed=6)
    t = add_noise(t, 15, seed=6)
    res = cp_als(t, 3, n_iter=40, tol=0)
    assert all(b <= a + 1e-9 for a, b in zip(res.errors, res.errors[1:]))


def test_hosvd_exact_for_multilinear_rank():
    t, _, _ = random_tucker_tensor((8, 9, 10), (2, 3, 4), seed=7)
    res = hosvd(t, (2, 3, 4))
    assert relative_error(t, res.to_tensor()) < 1e-10


def test_hosvd_error_bound_holds_and_hooi_improves():
    t, _, _ = random_tucker_tensor((10, 10, 10), (3, 3, 3), seed=8)
    noisy = add_noise(t, 5, seed=8)
    ranks = (3, 3, 3)
    h = hosvd(noisy, ranks)
    err = np.linalg.norm(noisy - h.to_tensor())
    assert err <= hosvd_error_bound(h.singular_values, ranks) + 1e-9
    o = hooi(noisy, ranks)
    assert np.linalg.norm(noisy - o.to_tensor()) <= err + 1e-9


def test_hooi_error_trace_and_orthonormal_factors():
    t = np.random.default_rng(9).standard_normal((7, 8, 9))
    res = hooi(t, (3, 3, 3), n_iter=20, tol=0)
    assert all(b <= a + 1e-9 for a, b in zip(res.errors, res.errors[1:]))
    for u in res.factors:
        assert np.allclose(u.T @ u, np.eye(3), atol=1e-10)
    assert abs(res.errors[-1] - relative_error(t, res.to_tensor())) < 1e-8


def test_st_hosvd_exact_and_cheaper_core_shape():
    t, _, _ = random_tucker_tensor((6, 7, 8), (2, 2, 3), seed=10)
    res = st_hosvd(t, (2, 2, 3), order=[2, 0, 1])
    assert res.core.shape == (2, 2, 3)
    assert relative_error(t, res.to_tensor()) < 1e-10


def test_invalid_ranks_rejected():
    with pytest.raises(ValueError):
        hosvd(np.zeros((3, 3, 3)), (4, 1, 1))


def test_compression_ratio():
    assert compression_ratio((100, 100, 100), (5, 5, 5)) == pytest.approx(1e6 / (125 + 1500))


def test_tensor_power_method_recovers_components():
    t, lam, q = orthogonal_symmetric_tensor(8, 4, seed=11)
    lams, vecs = tensor_power_method(t, 4, n_restarts=15, seed=0)
    assert np.allclose(np.sort(lams)[::-1], lam, atol=1e-6)
    overlap = np.abs(vecs.T @ q)
    assert np.allclose(np.sort(overlap.max(axis=1)), 1.0, atol=1e-6)


def test_completion_recovers_missing_entries():
    t, _, _ = random_cp_tensor((16, 16, 16), 2, seed=12)
    mask = low_rank_mask(t.shape, 0.6, seed=12)
    res = cp_complete(t, mask, 2, n_outer=80)
    rec = res.to_tensor()
    miss = ~mask
    assert np.linalg.norm((rec - t)[miss]) / np.linalg.norm(t[miss]) < 0.05


def test_corcondia_high_for_true_rank_low_for_overfit():
    t, _, _ = random_cp_tensor((10, 10, 10), 2, seed=13)
    t = add_noise(t, 30, seed=13)
    scan = rank_scan(t, 4, n_restarts=3)
    assert scan[2]["corcondia"] > 90
    assert scan[2]["corcondia"] > scan[4]["corcondia"]
    assert scan[2]["error"] < scan[1]["error"]

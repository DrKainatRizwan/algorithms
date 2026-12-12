import numpy as np
import pytest
from low_rank_recovery import *
from low_rank_recovery.video import synthetic_video


def rng(s=0):
    return np.random.default_rng(s)


def test_low_rank_matrix_rank():
    M = low_rank_matrix(30, 20, 3, rng())
    assert np.linalg.matrix_rank(M) == 3
    with pytest.raises(ValueError):
        low_rank_matrix(5, 5, 9, rng())


def test_soft_threshold_values():
    x = np.array([-3.0, -0.5, 0.0, 0.5, 2.0])
    assert np.allclose(soft_threshold(x, 1.0), [-2, 0, 0, 0, 1])


def test_svt_reduces_singular_values():
    M = low_rank_matrix(20, 20, 5, rng(1))
    X, r = svt_operator(M, 0.5)
    s0 = np.linalg.svd(M, compute_uv=False)
    s1 = np.linalg.svd(X, compute_uv=False)
    assert np.allclose(s1[:r], s0[:r] - 0.5, atol=1e-9)
    assert svt_operator(M, 1e6)[1] == 0


def test_svt_is_prox_of_nuclear_norm():
    r = rng(2)
    Y = r.standard_normal((8, 6)); tau = 0.7
    X, _ = svt_operator(Y, tau)
    f = lambda Z: 0.5 * np.linalg.norm(Z - Y) ** 2 + tau * nuclear_norm(Z)
    for _ in range(20):
        assert f(X) <= f(X + 0.01 * r.standard_normal(X.shape)) + 1e-12


def test_mask_fraction():
    m = random_mask((100, 100), 0.3, rng())
    assert abs(m.mean() - 0.3) < 0.03


def test_incoherence_bounds():
    M = low_rank_matrix(60, 50, 3, rng())
    mu = incoherence(M, 3)
    assert 1.0 <= mu <= 50 / 3 * 3


def test_svt_completion_recovers():
    r = rng(3)
    M = low_rank_matrix(50, 50, 2, r)
    mask = random_mask(M.shape, 0.6, r)
    out = svt_complete(M, mask, max_iter=800, tol=1e-5)
    assert relative_error(out.X, M) < 0.05


def test_als_completion_recovers():
    r = rng(4)
    M = low_rank_matrix(60, 40, 3, r)
    mask = random_mask(M.shape, 0.5, r)
    out = als_complete(M, mask, rank=3, reg=1e-6, max_iter=200)
    assert relative_error(out.X, M) < 1e-2


def test_soft_impute_beats_zero_fill():
    r = rng(5)
    M = low_rank_matrix(50, 50, 3, r)
    mask = random_mask(M.shape, 0.5, r)
    out = soft_impute(M, mask, lam=0.5, max_iter=500)
    assert relative_error(out.X, M) < relative_error(np.where(mask, M, 0), M)
    assert relative_error(out.X, M) < 0.2


def test_soft_impute_large_lambda_zero():
    r = rng(6)
    M = low_rank_matrix(20, 20, 2, r)
    out = soft_impute(M, np.ones(M.shape, bool), lam=1e4, max_iter=5)
    assert out.rank == 0


def test_pcp_alm_exact_recovery():
    r = rng(7)
    L0 = low_rank_matrix(80, 80, 3, r)
    S0 = sparse_corruption(L0.shape, 0.05, 5.0, r)
    out = pcp_alm(L0 + S0)
    assert relative_error(out.L, L0) < 1e-4
    assert relative_error(out.S, S0) < 1e-4
    assert out.rank == 3


def test_pcp_apg_recovers():
    r = rng(8)
    L0 = low_rank_matrix(60, 60, 2, r)
    S0 = sparse_corruption(L0.shape, 0.05, 5.0, r)
    out = pcp_apg(L0 + S0, max_iter=600)
    assert relative_error(out.L, L0) < 0.05


def test_pcp_reconstruction_identity():
    r = rng(9)
    M = low_rank_matrix(40, 40, 2, r) + sparse_corruption((40, 40), 0.05, 4.0, r)
    out = pcp_alm(M)
    assert np.linalg.norm(M - out.L - out.S) / np.linalg.norm(M) < 1e-6


def test_pcp_fails_with_dense_corruption():
    r = rng(10)
    L0 = low_rank_matrix(60, 60, 3, r)
    S0 = sparse_corruption(L0.shape, 0.6, 5.0, r)
    out = pcp_alm(L0 + S0)
    assert relative_error(out.L, L0) > 0.1


def test_video_separation():
    D, F = synthetic_video(12, 16, 20)
    out, fg = background_foreground(D)
    inter = np.sum(fg & F); union = np.sum(fg | F)
    assert inter / union > 0.7
    assert out.rank <= 4


def test_ratings_generator():
    full, obs, mask = synthetic_ratings(30, 20, 2, 0.4, 0.1, rng())
    assert full.min() >= 1 and full.max() <= 5
    assert np.all(obs[~mask] == 0)

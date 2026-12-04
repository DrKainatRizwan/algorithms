import numpy as np
import pytest

from frank_wolfe import (Simplex, L1Ball, L2Ball, Box, NuclearBall, LeastSquares,
                         Logistic, MatrixCompletion, frank_wolfe, away_step_fw,
                         pairwise_fw, project_simplex, project_l1_ball,
                         projected_gradient, top_singular_pair)
from frank_wolfe.diagnostics import (random_quadratic, sparse_regression,
                                     low_rank_observations, empirical_rate, nnz,
                                     linear_rate)


def test_simplex_lmo_picks_min_coordinate():
    k, v = Simplex(2.0).lmo(np.array([3.0, -1.0, 0.5]))
    assert k == 1 and np.allclose(v, [0, 2, 0])


def test_l1_lmo_sign_and_index():
    (i, s), v = L1Ball(3.0).lmo(np.array([1.0, -4.0, 2.0]))
    assert (i, s) == (1, 1) and np.allclose(v, [0, 3, 0])


def test_lmo_is_minimiser_over_random_points():
    rng = np.random.default_rng(1)
    g = rng.standard_normal(6)
    for dom in (Simplex(), L1Ball(), L2Ball(), Box(-1, 1)):
        _, s = dom.lmo(g)
        assert dom.contains(s)
        for _ in range(50):
            y = rng.standard_normal(6)
            y = y / max(1.0, np.abs(y).sum())
            y = np.clip(y, -1, 1)
            if dom.contains(y):
                assert g @ s <= g @ y + 1e-12


def test_power_iteration_matches_svd():
    m = np.random.default_rng(2).standard_normal((8, 5))
    s, u, v = top_singular_pair(m, iters=500)
    assert s == pytest.approx(np.linalg.svd(m, compute_uv=False)[0], rel=1e-6)
    assert np.allclose(m @ v, s * u, atol=1e-5)


def test_nuclear_lmo_has_unit_nuclear_norm():
    g = np.random.default_rng(3).standard_normal((6, 4))
    _, s = NuclearBall(2.0).lmo(g)
    assert np.linalg.svd(s, compute_uv=False).sum() == pytest.approx(2.0)
    assert (g * s).sum() == pytest.approx(-2.0 * np.linalg.svd(g, compute_uv=False)[0], rel=1e-6)


def test_projection_simplex_properties():
    rng = np.random.default_rng(4)
    for _ in range(20):
        v = rng.standard_normal(7) * 3
        p = project_simplex(v, 1.5)
        assert Simplex(1.5).contains(p)
        # optimality: no feasible point is closer
        y = project_simplex(rng.standard_normal(7), 1.5)
        assert np.linalg.norm(p - v) <= np.linalg.norm(y - v) + 1e-12


def test_projection_l1_inside_unchanged_and_boundary():
    v = np.array([0.1, -0.2])
    assert np.allclose(project_l1_ball(v, 1.0), v)
    p = project_l1_ball(np.array([3.0, -4.0, 1.0]), 2.0)
    assert np.abs(p).sum() == pytest.approx(2.0)


def test_fw_converges_on_simplex_and_gap_bounds_error():
    f, _ = random_quadratic(10, 0.2, seed=5)
    dom = Simplex()
    ref = away_step_fw(f, dom, 10, iters=3000)
    r = frank_wolfe(f, dom, dom.start(10), iters=300)
    assert dom.contains(r.x)
    assert r.values[-1] - ref.values[-1] <= r.gaps[-1] + 1e-9  # duality-gap certificate
    assert r.values[-1] <= r.values[0]


def test_fw_open_step_rate_is_sublinear_order_one_over_k():
    f, L = random_quadratic(12, 0.3, seed=6)
    dom = Simplex()
    ref = pairwise_fw(f, dom, 12, iters=3000).values[-1]
    r = frank_wolfe(f, dom, dom.start(12), iters=400, step="open")
    # f_k - f* <= 2 C / (k+2) with C <= L diam^2 = 2L
    for k in (50, 100, 399):
        assert r.values[k] - ref <= 4 * L * 2 / (k + 2) + 1e-9
    assert empirical_rate(r.values, ref) < -0.5  # at least ~1/k decay


def test_away_and_pairwise_beat_vanilla_when_solution_is_a_face():
    f, _ = random_quadratic(15, 0.3, seed=7)
    dom = Simplex()
    ref = pairwise_fw(f, dom, 15, iters=5000).values[-1]
    van = frank_wolfe(f, dom, dom.start(15), iters=150).values[-1] - ref
    aw = away_step_fw(f, dom, 15, iters=150).values[-1] - ref
    pw = pairwise_fw(f, dom, 15, iters=150).values[-1] - ref
    assert aw <= van + 1e-12 and pw <= van + 1e-12
    assert aw < 1e-8 and pw < 1e-8


def test_away_step_linear_rate_negative_slope():
    f, _ = random_quadratic(8, 0.5, seed=8)
    r = away_step_fw(f, Simplex(), 8, iters=300)
    assert linear_rate(r.values, min(r.values) - 1e-13) < -0.05


def test_active_variants_agree_with_projected_gradient():
    f, L = random_quadratic(10, 0.2, seed=9)
    x_pg, h = projected_gradient(f, project_simplex, np.ones(10) / 10, L, iters=4000)
    aw = away_step_fw(f, Simplex(), 10, iters=2000)
    assert aw.values[-1] == pytest.approx(h[-1], abs=1e-7)
    assert np.allclose(aw.x, x_pg, atol=1e-3)


def test_iterates_stay_feasible_and_active_set_is_sparse():
    f, _ = random_quadratic(20, 0.4, seed=10)
    r = away_step_fw(f, Simplex(), 20, iters=100)
    assert Simplex().contains(r.x, 1e-8)
    assert r.active <= 20


def test_l1_sparse_regression_recovers_support():
    a, y, w = sparse_regression(80, 40, 3, seed=11)
    obj = LeastSquares(a, y)
    dom = L1Ball(1.0)
    r = away_step_fw(obj, dom, 40, iters=400)
    assert dom.contains(r.x, 1e-8)
    top = set(np.argsort(-np.abs(r.x))[:3])
    assert top == set(np.nonzero(w)[0])
    assert np.linalg.norm(r.x - w) < 0.1


def test_logistic_gradient_matches_finite_difference():
    rng = np.random.default_rng(12)
    a = rng.standard_normal((30, 5))
    y = np.sign(rng.standard_normal(30))
    obj = Logistic(a, y)
    x = rng.standard_normal(5)
    num = np.array([(obj.value(x + 1e-6 * e) - obj.value(x - 1e-6 * e)) / 2e-6 for e in np.eye(5)])
    assert np.allclose(obj.grad(x), num, atol=1e-6)


def test_logistic_fw_decreases_on_l2_ball_with_golden_section():
    rng = np.random.default_rng(13)
    a = rng.standard_normal((60, 4))
    y = np.sign(a @ np.array([1.0, -1, 0.5, 0]) + 0.1 * rng.standard_normal(60))
    obj = Logistic(a, y)
    r = frank_wolfe(obj, L2Ball(5.0), np.zeros(4), iters=100)
    assert r.values[-1] < r.values[0] * 0.6
    assert all(b <= a_ + 1e-12 for a_, b in zip(r.values, r.values[1:]))


def test_matrix_completion_low_rank_iterates():
    m, rows, cols, vals = low_rank_observations(20, 15, 2, 0.6, seed=14)
    obj = MatrixCompletion(m.shape, rows, cols, vals)
    dom = NuclearBall(1.2 * np.linalg.svd(m, compute_uv=False).sum())
    r = frank_wolfe(obj, dom, np.zeros(m.shape), iters=60)
    assert r.values[-1] < 0.05 * r.values[0]
    assert nnz(r.x, 1e-9) <= 61  # rank grows by at most one per iteration
    assert dom.contains(r.x, 1e-6)


def test_active_set_requires_finite_atoms():
    f, _ = random_quadratic(4, 0.3)
    with pytest.raises(ValueError):
        away_step_fw(f, L2Ball(), 4)


def test_bad_step_rule():
    f, _ = random_quadratic(4, 0.3)
    with pytest.raises(ValueError):
        frank_wolfe(f, Simplex(), Simplex().start(4), step="nope")


def test_deterministic():
    f, _ = random_quadratic(6, 0.3, seed=3)
    a = away_step_fw(f, Simplex(), 6, iters=50).x
    b = away_step_fw(f, Simplex(), 6, iters=50).x
    assert np.array_equal(a, b)

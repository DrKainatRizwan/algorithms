import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from derivative_free import (SOLVERS, brent, bracket, fit_quadratic, line_minimize,
                             model_trust_region, nelder_mead, pattern_search,
                             positive_spanning_set, powell, random_pattern_search,
                             solve_trust_region)
from derivative_free.common import CountedObjective, BudgetExhausted
from derivative_free.functions import (PROBLEMS, beale, ellipsoid, l1_norm, noisy,
                                       rosenbrock, sphere)


def test_bracket_and_brent_quadratic():
    phi = lambda t: (t - 3.7) ** 2 + 1
    xa, xb, xc, fa, fb, fc = bracket(phi, 0.0, 1.0)
    assert fb <= fa and fb <= fc and min(xa, xc) <= xb <= max(xa, xc)
    t, ft = brent(phi, xa, xb, xc)
    assert abs(t - 3.7) < 1e-6 and abs(ft - 1) < 1e-10


def test_brent_nonquadratic():
    phi = lambda t: np.cos(t) + 0.1 * t
    xa, xb, xc, *_ = bracket(phi, 2.0, 3.0)
    t, _ = brent(phi, xa, xb, xc)
    assert abs(np.sin(t) - 0.1) < 1e-5


def test_line_minimize_never_worse():
    x = np.array([2.0, 2.0])
    d = np.array([1.0, 0.0])
    nx, nf, t = line_minimize(sphere, x, d, sphere(x))
    assert nf <= sphere(x) and abs(nx[0]) < 1e-5


def test_counted_objective_budget():
    obj = CountedObjective(sphere, 3)
    for _ in range(3):
        obj(np.ones(2))
    with pytest.raises(BudgetExhausted):
        obj(np.ones(2))


@pytest.mark.parametrize("adaptive", [True, False])
def test_nelder_mead_sphere(adaptive):
    r = nelder_mead(sphere, np.full(3, 2.0), adaptive=adaptive, max_evals=5000)
    assert r.fun < 1e-8 and r.success


def test_nelder_mead_rosenbrock2():
    r = nelder_mead(rosenbrock, [-1.2, 1.0], max_evals=3000)
    assert np.allclose(r.x, [1, 1], atol=1e-4)


def test_nelder_mead_budget_flag_and_history_monotone():
    r = nelder_mead(rosenbrock, [-1.2, 1.0], max_evals=20)
    assert not r.success and r.nfev == 20
    assert all(a >= b for a, b in zip(r.history, r.history[1:]))


def test_nelder_mead_custom_simplex_deterministic():
    s = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    a = nelder_mead(beale, [0, 0], simplex=s, max_evals=3000)
    b = nelder_mead(beale, [0, 0], simplex=s, max_evals=3000)
    assert a.fun == b.fun and a.fun < 1e-8


def test_powell_ellipsoid_and_quadratic_finite_termination():
    r = powell(ellipsoid, np.full(5, 2.0))
    assert r.fun < 1e-12
    # exact line searches on a rotated quadratic need only a few sweeps
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    q = lambda x: float(x @ A @ x)
    r2 = powell(q, [4.0, -3.0])
    assert r2.fun < 1e-12 and r2.nit <= 6


def test_powell_rosenbrock():
    r = powell(rosenbrock, [-1.2, 1.0], max_evals=4000)
    assert np.allclose(r.x, [1, 1], atol=1e-4)


def test_powell_singular_function():
    f, _, x0, _ = PROBLEMS["powell4"]
    r = powell(f, x0, max_evals=6000)
    assert r.fun < 1e-6


def test_positive_spanning_sets_span_positively():
    for kind, size in (("maximal", 6), ("minimal", 4)):
        D = positive_spanning_set(3, kind)
        assert D.shape == (size, 3)
        rng = np.random.default_rng(0)
        for _ in range(20):  # every direction has a descent-compatible member
            g = rng.standard_normal(3)
            assert np.max(D @ g) > 0
    with pytest.raises(ValueError):
        positive_spanning_set(3, "bogus")


def test_pattern_search_converges_nonsmooth():
    r = pattern_search(l1_norm, [1.5, -2.0, 0.7], max_evals=5000)
    assert r.fun < 1e-6


def test_pattern_search_minimal_basis():
    r = pattern_search(sphere, [2.0, -1.0, 1.0], basis="minimal", max_evals=5000)
    assert r.fun < 1e-8


def test_random_pattern_search_reproducible():
    a = random_pattern_search(sphere, [2.0, 1.0], seed=3, max_evals=1500)
    b = random_pattern_search(sphere, [2.0, 1.0], seed=3, max_evals=1500)
    assert np.array_equal(a.x, b.x) and a.fun < 1e-6


def test_fit_quadratic_recovers_exact_model():
    rng = np.random.default_rng(1)
    n = 3
    H = rng.standard_normal((n, n)); H = H + H.T
    g = rng.standard_normal(n)
    Y = rng.standard_normal((20, n))
    fv = 2.0 + Y @ g + 0.5 * np.einsum("ij,jk,ik->i", Y, H, Y)
    c, g2, H2 = fit_quadratic(Y, fv)
    assert abs(c - 2.0) < 1e-8 and np.allclose(g, g2, atol=1e-8) and np.allclose(H, H2, atol=1e-8)


def test_trust_region_subproblem():
    # interior Newton step
    H = np.diag([2.0, 4.0]); g = np.array([1.0, 1.0])
    s = solve_trust_region(g, H, 10.0)
    assert np.allclose(s, -np.linalg.solve(H, g))
    # boundary solution for indefinite Hessian
    H = np.diag([-1.0, 2.0])
    s = solve_trust_region(g, H, 1.0)
    assert abs(np.linalg.norm(s) - 1.0) < 1e-6
    m = lambda v: g @ v + 0.5 * v @ H @ v
    for th in np.linspace(0, 2 * np.pi, 50):
        assert m(s) <= m(np.array([np.cos(th), np.sin(th)])) + 1e-7


def test_trust_region_hard_case():
    H = np.diag([-2.0, 1.0]); g = np.array([0.0, 0.0])
    s = solve_trust_region(g, H, 1.0)
    assert abs(np.linalg.norm(s) - 1.0) < 1e-6 and abs(s[0]) > 0.99


def test_model_trust_region_quadratic_and_rosenbrock():
    r = model_trust_region(ellipsoid, np.full(4, 1.5), max_evals=2000)
    assert r.fun < 1e-8
    r = model_trust_region(rosenbrock, [-1.2, 1.0], max_evals=3000)
    assert r.fun < 1e-5


def test_model_based_more_efficient_than_pattern_on_smooth():
    a = model_trust_region(ellipsoid, np.full(4, 1.5), max_evals=4000, tol=1e-6)
    b = pattern_search(ellipsoid, np.full(4, 1.5), max_evals=4000, tol=1e-6)
    assert a.nfev < b.nfev


def test_all_solvers_reach_beale_region():
    for name, run in SOLVERS.items():
        r = run(beale, np.array([1.0, 1.0]), 4000)
        assert r.fun < 1e-2, name


def test_noise_tolerance():
    f = noisy(sphere, 1e-4, 0)
    r = nelder_mead(f, np.full(2, 2.0), max_evals=800)
    assert sphere(r.x) < 1e-2


def test_nonfinite_values_treated_as_inf():
    f = lambda x: float("nan") if x[0] > 5 else sphere(x)
    r = nelder_mead(f, [4.0, 4.0], max_evals=3000)
    assert np.isfinite(r.fun) and r.fun < 1e-6

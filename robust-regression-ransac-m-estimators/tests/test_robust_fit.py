import numpy as np
import pytest

from robust_fit import (LOSSES, breakdown_curve, circle_residuals, coef_error, contaminate,
                        fit_circle, fit_line_total, hat_values, huber, irls, l1_regression,
                        lmeds, make_circle_data, make_line_data, make_linear_data, mad_scale,
                        ols, ransac, ransac_linear, repeated_median, required_iterations,
                        theil_sen, theil_sen_multivariate, tukey)

TRUE = np.array([2.0, 1.0])


def line(frac=0.0, seed=0, n=200, leverage=False):
    x, y = make_line_data(n, 2.0, 1.0, 0.2, seed)
    if frac:
        X, y, m = contaminate(x[:, None], y, frac, seed + 5, leverage=leverage)
        return X[:, 0], y
    return x, y


def test_mad_matches_sigma():
    r = np.random.default_rng(0).normal(0, 2.0, 20000)
    assert abs(mad_scale(r) - 2.0) < 0.06


@pytest.mark.parametrize("name", list(LOSSES))
def test_loss_weight_psi_consistency(name):
    L = LOSSES[name]()
    u = np.linspace(-6, 6, 25)
    u = u[u != 0]
    assert np.allclose(L.psi(u), L.weight(u) * u)
    assert np.all(L.rho(u) >= 0) and np.allclose(L.rho(u), L.rho(-u))


def test_psi_is_derivative_of_rho():
    for name in LOSSES:
        L = LOSSES[name]()
        u = np.linspace(-3, 3, 13)
        h = 1e-6
        num = (L.rho(u + h) - L.rho(u - h)) / (2 * h)
        assert np.allclose(num, L.psi(u), atol=1e-5)


def test_tukey_redescends_to_zero():
    assert tukey().weight(np.array([10.0]))[0] == 0.0


def test_ols_recovers_clean_line():
    x, y = line()
    r = ols(x, y)
    assert coef_error(np.r_[r.coef, r.intercept], TRUE) < 0.1


def test_ols_breaks_but_huber_survives_vertical_outliers():
    x, y = line(0.2)
    bad = ols(x, y)
    good = irls(x, y, huber())
    assert coef_error(np.r_[bad.coef, bad.intercept], TRUE) > 0.3
    assert coef_error(np.r_[good.coef, good.intercept], TRUE) < 0.15
    assert good.converged


def test_tukey_beats_huber_with_leverage_points():
    x, y = line(0.25, leverage=True)
    h = irls(x, y, huber())
    t = irls(x, y, tukey(), init="l1")
    eh = coef_error(np.r_[h.coef, h.intercept], TRUE)
    et = coef_error(np.r_[t.coef, t.intercept], TRUE)
    assert et < 0.2 and et < eh


def test_irls_weights_flag_outliers():
    X, y = make_line_data(200, 2, 1, 0.2, 1)
    Xc, yc, mask = contaminate(X[:, None], y, 0.15, 3)
    r = irls(Xc, yc, tukey())
    assert r.weights[mask].max() < 0.05
    assert np.median(r.weights[~mask]) > 0.8


def test_l1_regression_is_median_regression():
    # LAD of a constant model equals the median
    y = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    r = l1_regression(np.zeros((5, 1)), y)
    assert abs(r.intercept - 3.0) < 1e-3


def test_multivariate_irls():
    X, y = make_linear_data(300, [1.0, -2.0, 0.5], 0.7, 0.1, seed=2)
    Xc, yc, _ = contaminate(X, y, 0.2, 4)
    r = irls(Xc, yc, tukey())
    assert coef_error(np.r_[r.coef, r.intercept], [1, -2, 0.5, 0.7]) < 0.1


def test_required_iterations_formula():
    assert required_iterations(0.5, 2, 0.99) == 17
    assert required_iterations(1.0, 3) == 1
    assert required_iterations(0.0, 3) > 10**6


def test_ransac_linear_with_half_outliers():
    x, y = line(0.45, seed=7)
    r = ransac_linear(x, y, threshold=0.6, seed=1)
    assert coef_error(r.model, TRUE) < 0.1
    assert r.inliers.sum() > 100


def test_ransac_deterministic_and_adaptive():
    x, y = line(0.1, seed=3)
    a = ransac_linear(x, y, 0.6, seed=4, max_iter=1000)
    b = ransac_linear(x, y, 0.6, seed=4, max_iter=1000)
    assert np.allclose(a.model, b.model) and a.n_iter == b.n_iter
    assert a.n_iter < 100  # adaptive stopping


def test_ransac_count_vs_msac_both_work():
    x, y = line(0.3, seed=9)
    for s in ("count", "msac"):
        r = ransac_linear(x, y, 0.6, seed=2, scoring=s)
        assert coef_error(r.model, TRUE) < 0.15


def test_lmeds_high_breakdown():
    x, y = line(0.4, seed=11)
    r = lmeds(x, y, 400, seed=0)
    assert coef_error(r.model, TRUE) < 0.1


def test_circle_ransac():
    P, mask = make_circle_data(300, outlier_fraction=0.4, seed=5)
    r = ransac(P, fit_circle, circle_residuals, 3, 0.2, seed=0, max_iter=2000)
    assert np.allclose(r.model, [1, -2, 3], atol=0.1)
    assert (r.inliers & mask).sum() > 0.9 * mask.sum()


def test_circle_fit_exact_three_points():
    t = np.array([0.3, 2.0, 4.0])
    P = np.c_[2 + 5 * np.cos(t), -1 + 5 * np.sin(t)]
    assert np.allclose(fit_circle(P), [2, -1, 5])
    assert np.isnan(fit_circle(np.array([[0, 0], [1, 1], [2, 2.0]]))).all()


def test_total_line_vertical():
    P = np.array([[3.0, 0], [3.0, 1], [3.0, 5]])
    m = fit_line_total(P)
    assert abs(abs(m[0]) - 1) < 1e-12 and abs(m[2] / m[0] + 3) < 1e-9


def test_theil_sen_exact_on_noiseless():
    x = np.arange(10.0)
    s, b = theil_sen(x, 3 * x - 2)
    assert (s, b) == (pytest.approx(3.0), pytest.approx(-2.0))


def test_theil_sen_and_repeated_median_robust():
    x, y = line(0.25, seed=13, n=120)
    for fn in (theil_sen, repeated_median):
        s, b = fn(x, y)
        assert coef_error([s, b], TRUE) < 0.15


def test_repeated_median_survives_more_than_theil_sen():
    x = np.arange(40.0)
    y = 2 * x + 1
    y[:18] = -50 + 7 * x[:18]  # 45% coherent contamination
    ts = theil_sen(x, y)
    rm = repeated_median(x, y)
    assert coef_error(rm, TRUE) < coef_error(ts, TRUE)
    assert coef_error(rm, TRUE) < 1e-6


def test_theil_sen_multivariate():
    X, y = make_linear_data(150, [1.5, -1.0], 0.5, 0.05, seed=6)
    Xc, yc, _ = contaminate(X, y, 0.15, 8)
    c, b = theil_sen_multivariate(Xc, yc, 800, seed=1)
    assert coef_error(np.r_[c, b], [1.5, -1.0, 0.5]) < 0.15


def test_hat_values_sum_and_leverage_flag():
    X = np.random.default_rng(0).normal(size=(50, 2))
    X[0] = [20, 20]
    h = hat_values(X)
    assert h.sum() == pytest.approx(3.0)
    assert h.argmax() == 0 and h[0] > 0.8


def test_breakdown_curve_monotone_gap():
    x, y = make_line_data(150, 2, 1, 0.2, 0)
    X = x[:, None]
    est_ols = lambda X, y: np.r_[ols(X, y).coef, ols(X, y).intercept]
    est_t = lambda X, y: (lambda r: np.r_[r.coef, r.intercept])(irls(X, y, tukey()))
    fr = [0.1, 0.3]
    c_ols = breakdown_curve(est_ols, X, y, TRUE, fr, trials=3)
    c_t = breakdown_curve(est_t, X, y, TRUE, fr, trials=3)
    assert all(t < o for t, o in zip(c_t, c_ols))

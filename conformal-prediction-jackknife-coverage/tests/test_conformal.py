import math
import numpy as np
import pytest

from conformal_pred import (Ridge, QuantileLinear, SoftmaxRegression, conformal_quantile,
                            SplitConformalRegressor, CQR, SplitConformalClassifier,
                            JackknifePlus, CVPlus, full_conformal_ridge, AdaptiveConformal,
                            coverage, mean_width, set_coverage, mean_set_size,
                            worst_slice_coverage, data)


def test_conformal_quantile_index_and_inf():
    s = np.arange(1.0, 10.0)  # n=9, alpha=.2 -> k=ceil(10*.8)=8
    assert conformal_quantile(s, 0.2) == 8.0
    assert conformal_quantile(s, 0.05) == math.inf


def test_ridge_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = 2 + X @ np.array([1.0, -2.0, 0.5])
    m = Ridge(1e-6).fit(X, y)
    assert np.allclose(m.coef_, [2, 1, -2, 0.5], atol=1e-4)


def test_quantile_regression_calibrated():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 2))
    y = X[:, 0] + rng.normal(size=2000)
    for tau in (0.1, 0.9):
        m = QuantileLinear(tau).fit(X, y)
        assert abs(np.mean(y <= m.predict(X)) - tau) < 0.03


def test_softmax_learns_blobs():
    rng = np.random.default_rng(2)
    X, y = data.gaussian_blobs(600, 3, 4, rng, sep=3.0)
    m = SoftmaxRegression(3).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.9
    assert np.allclose(m.predict_proba(X).sum(axis=1), 1)


def _avg_cov(make, trials=40, seed=0):
    covs = []
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        X, y, _ = data.hetero_regression(400, 4, rng)
        Xt, yt, _ = data.hetero_regression(1000, 4, rng)
        lo, hi = make(X, y, Xt, rng)
        covs.append(coverage(yt, lo, hi))
    return float(np.mean(covs))


def test_split_conformal_marginal_coverage():
    def make(X, y, Xt, rng):
        return SplitConformalRegressor(alpha=0.1).fit(X, y, rng).predict_interval(Xt)
    assert abs(_avg_cov(make) - 0.9) < 0.015


def test_split_coverage_at_least_nominal_small_n():
    covs = []
    for t in range(200):
        rng = np.random.default_rng(100 + t)
        X, y, _ = data.hetero_regression(40, 2, rng)
        Xt, yt, _ = data.hetero_regression(300, 2, rng)
        lo, hi = SplitConformalRegressor(alpha=0.2).fit(X, y, rng).predict_interval(Xt)
        covs.append(coverage(yt, lo, hi))
    assert np.mean(covs) >= 0.8 - 0.01


def test_cqr_better_conditional_coverage_than_plain():
    rng = np.random.default_rng(5)
    X, y, _ = data.hetero_regression(4000, 3, rng)
    Xt, yt, sd = data.hetero_regression(6000, 3, rng)
    feat = lambda Z: np.hstack([Z, np.abs(Z[:, :1])])
    lo, hi = CQR(0.1, features=feat).fit(X, y, rng).predict_interval(Xt)
    lo0, hi0 = SplitConformalRegressor(alpha=0.1).fit(X, y, rng).predict_interval(Xt)
    assert abs(coverage(yt, lo, hi) - 0.9) < 0.03
    w_cqr = worst_slice_coverage((yt >= lo) & (yt <= hi), sd)
    w_plain = worst_slice_coverage((yt >= lo0) & (yt <= hi0), sd)
    assert w_cqr > w_plain + 0.05


def test_normalized_scores_adapt_width():
    rng = np.random.default_rng(6)
    X, y, _ = data.hetero_regression(3000, 3, rng)
    m = SplitConformalRegressor(alpha=0.1, normalized=True).fit(X, y, rng)
    Xa = np.zeros((1, 3)); Xb = np.zeros((1, 3)); Xb[0, 0] = 2.5
    la, ha = m.predict_interval(Xa); lb, hb = m.predict_interval(Xb)
    wa, wb = (ha - la)[0], (hb - lb)[0]
    assert wb > 2 * wa


def test_jackknife_plus_coverage_and_cvplus():
    cj, cc = [], []
    for t in range(25):
        rng = np.random.default_rng(300 + t)
        X, y, _ = data.hetero_regression(80, 3, rng)
        Xt, yt, _ = data.hetero_regression(500, 3, rng)
        cj.append(coverage(yt, *JackknifePlus(alpha=0.1).fit(X, y).predict_interval(Xt)))
        cc.append(coverage(yt, *CVPlus(alpha=0.1, n_folds=8).fit(X, y, rng).predict_interval(Xt)))
    assert np.mean(cj) >= 0.8 and abs(np.mean(cj) - 0.9) < 0.04
    assert np.mean(cc) >= 0.8 and abs(np.mean(cc) - 0.9) < 0.04


def test_jackknife_plus_infinite_when_alpha_too_small():
    rng = np.random.default_rng(7)
    X, y, _ = data.hetero_regression(10, 2, rng)
    lo, hi = JackknifePlus(alpha=0.01).fit(X, y).predict_interval(X[:3])
    assert np.all(lo == -np.inf) and np.all(hi == np.inf)


def test_full_conformal_matches_split_style_coverage_and_contains_ridge_fit():
    rng = np.random.default_rng(8)
    X, y, _ = data.hetero_regression(60, 2, rng)
    Xt, yt, _ = data.hetero_regression(150, 2, rng)
    lo, hi = full_conformal_ridge(X, y, Xt, alpha=0.1, grid_size=200)
    pred = Ridge(1.0).fit(X, y).predict(Xt)
    assert np.all((lo <= pred + 0.1) & (hi >= pred - 0.1))
    assert 0.8 <= coverage(yt, lo, hi) <= 0.98


def test_classifier_sets_coverage_lac_aps():
    for score in ("lac", "aps"):
        covs = []
        for t in range(20):
            rng = np.random.default_rng(400 + t)
            # one draw so calibration and test share class centres
            rng_a = np.random.default_rng(400 + t)
            Xall, yall = data.gaussian_blobs(2100, 4, 3, rng_a, sep=1.2)
            X, y, Xt, yt = Xall[:600], yall[:600], Xall[600:], yall[600:]
            c = SplitConformalClassifier(lambda: SoftmaxRegression(4), 0.1, score).fit(X, y, rng)
            covs.append(set_coverage(yt, c.predict_set(Xt, rng)))
        assert abs(np.mean(covs) - 0.9) < 0.02, score


def test_mondrian_class_conditional_coverage():
    rng = np.random.default_rng(11)
    Xall, yall = data.gaussian_blobs(9000, 3, 2, np.random.default_rng(12), sep=1.0)
    X, y, Xt, yt = Xall[:3000], yall[:3000], Xall[3000:], yall[3000:]
    c = SplitConformalClassifier(lambda: SoftmaxRegression(3), 0.1, "lac", mondrian=True).fit(X, y, rng)
    S = c.predict_set(Xt, rng)
    for k in range(3):
        assert abs(S[yt == k, k].mean() - 0.9) < 0.04
    assert mean_set_size(S) >= 1.0


def test_aps_invalid_score_name():
    with pytest.raises(ValueError):
        SplitConformalClassifier(lambda: SoftmaxRegression(2), score="nope")


def test_adaptive_conformal_restores_coverage_under_shift():
    rng = np.random.default_rng(13)
    X, y = data.shifting_stream(3000, 5, rng, shift_at=1000)
    model = Ridge(1.0).fit(X[:500], y[:500])
    def run(gamma):
        ac = AdaptiveConformal(model.predict, 0.1, gamma, window=200)
        ac.warm_start(X[500:700], y[500:700])
        cov = [ac.step(X[t], y[t])[2] for t in range(1000, 3000)]
        return np.mean(cov), ac
    static, _ = run(0.0)
    adaptive, ac = run(0.02)
    assert adaptive > static
    assert abs(adaptive - 0.9) < 0.03
    assert len(ac.alpha_history) == 2001


def test_metrics_basic():
    y = np.array([0.0, 1, 2, 3])
    lo, hi = y - 0.5, y + np.array([0.5, 0.5, -1, 0.5])
    assert coverage(y, lo, hi) == 0.75
    assert mean_width(np.array([0, 0.]), np.array([1, np.inf])) == 1.0
    sets = np.array([[1, 0, 1], [0, 1, 0]], bool)
    assert set_coverage(np.array([2, 0]), sets) == 0.5 and mean_set_size(sets) == 1.5

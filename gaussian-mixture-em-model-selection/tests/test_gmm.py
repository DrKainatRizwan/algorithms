import numpy as np
import pytest

from mixture_em import (
    GaussianMixture, adjusted_rand_index, aic, bic, icl, kmeans, kmeans_plusplus,
    make_anisotropic, make_blobs, match_means, n_parameters, purity, select_components,
)
from mixture_em.densities import component_log_prob, gaussian_log_pdf, logsumexp

CENTERS = np.array([[0.0, 0.0], [6.0, 6.0], [-6.0, 6.0]])


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(600, CENTERS, 1.0, np.random.default_rng(1))


def test_logsumexp_stable():
    a = np.array([[1000.0, 1000.0], [-1000.0, -1001.0]])
    out = logsumexp(a, axis=1)
    assert np.allclose(out, [1000 + np.log(2), -1000 + np.log(1 + np.exp(-1))])


def test_gaussian_log_pdf_matches_closed_form():
    x = np.array([[0.5, -1.0]])
    cov = np.array([[2.0, 0.3], [0.3, 1.0]])
    diff = x[0]
    expect = -0.5 * (2 * np.log(2 * np.pi) + np.log(np.linalg.det(cov))
                     + diff @ np.linalg.inv(cov) @ diff)
    assert gaussian_log_pdf(x, np.zeros(2), cov)[0] == pytest.approx(expect)


def test_diag_matches_full_density():
    X = np.random.default_rng(0).standard_normal((5, 3))
    means = np.zeros((2, 3))
    var = np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 2.0]])
    full = np.stack([np.diag(v) for v in var])
    a = component_log_prob(X, means, var, "diag")
    b = component_log_prob(X, means, full, "full")
    assert np.allclose(a, b)


def test_kmeanspp_returns_data_points():
    X = np.random.default_rng(2).standard_normal((50, 2))
    c = kmeans_plusplus(X, 5, np.random.default_rng(0))
    assert all(any(np.allclose(ci, x) for x in X) for ci in c)


def test_kmeans_recovers_blobs(blobs):
    X, y = blobs
    _, labels, inertia = kmeans(X, 3, np.random.default_rng(0))
    assert adjusted_rand_index(labels, y) > 0.95 and inertia > 0


def test_em_loglik_monotone(blobs):
    X, _ = blobs
    g = GaussianMixture(3, init="random", tol=1e-10, seed=3).fit(X)
    h = np.array(g.history_)
    assert np.all(np.diff(h) >= -1e-9)


@pytest.mark.parametrize("ct", ["full", "diag", "spherical", "tied"])
def test_recovers_parameters_all_covariance_types(blobs, ct):
    X, y = blobs
    g = GaussianMixture(3, covariance_type=ct, n_init=2, seed=0).fit(X)
    assert g.converged_
    assert match_means(g.means_, CENTERS) < 0.25
    assert adjusted_rand_index(g.predict(X), y) > 0.95
    assert g.weights_.sum() == pytest.approx(1.0)


def test_responsibilities_sum_to_one(blobs):
    X, _ = blobs
    g = GaussianMixture(3, seed=0).fit(X)
    assert np.allclose(g.predict_proba(X).sum(1), 1.0)


def test_deterministic_given_seed(blobs):
    X, _ = blobs
    a = GaussianMixture(3, init="random", seed=7).fit(X)
    b = GaussianMixture(3, init="random", seed=7).fit(X)
    assert np.allclose(a.means_, b.means_) and a.n_iter_ == b.n_iter_


def test_full_beats_spherical_on_anisotropic():
    X, _ = make_anisotropic(900, CENTERS, np.random.default_rng(4))
    full = GaussianMixture(3, "full", n_init=3).fit(X)
    sph = GaussianMixture(3, "spherical", n_init=3).fit(X)
    assert bic(full, X) < bic(sph, X)


def test_n_parameters_counts():
    assert n_parameters(3, 2, "full") == 3 * 3 + 6 + 2
    assert n_parameters(3, 2, "diag") == 6 + 6 + 2
    assert n_parameters(3, 2, "spherical") == 3 + 6 + 2
    assert n_parameters(3, 2, "tied") == 3 + 6 + 2


def test_bic_selects_true_k(blobs):
    X, _ = blobs
    res = select_components(X, range(1, 6), ("full",), n_init=2)
    assert res.best_k == 3


def test_criteria_ordering(blobs):
    X, _ = blobs
    g = GaussianMixture(3, seed=0).fit(X)
    assert icl(g, X) >= bic(g, X)
    assert np.isfinite(aic(g, X))


def test_sampling_roundtrip():
    g = GaussianMixture(3, seed=0).fit(make_blobs(600, CENTERS, 1.0, np.random.default_rng(1))[0])
    S, lab = g.sample(3000, np.random.default_rng(5))
    g2 = GaussianMixture(3, seed=0, n_init=2).fit(S)
    assert match_means(g2.means_, g.means_) < 0.3
    assert set(lab) <= {0, 1, 2}


def test_anomaly_scores_flag_outliers(blobs):
    X, _ = blobs
    g = GaussianMixture(3, seed=0).fit(X)
    thr = g.anomaly_threshold(X, 0.01)
    far = np.array([[30.0, -30.0], [0.0, 20.0]])
    assert np.all(g.score_samples(far) < thr)


def test_regularisation_prevents_collapse():
    X = np.vstack([np.zeros((30, 2)), np.random.default_rng(0).standard_normal((30, 2)) + 5])
    g = GaussianMixture(2, reg_covar=1e-4, seed=0).fit(X)
    assert np.isfinite(g.lower_bound_)


def test_metrics_known_values():
    a = np.array([0, 0, 1, 1])
    assert adjusted_rand_index(a, np.array([1, 1, 0, 0])) == pytest.approx(1.0)
    assert purity(a, np.array([0, 1, 0, 1])) == pytest.approx(0.5)


def test_invalid_args():
    with pytest.raises(ValueError):
        GaussianMixture(2, covariance_type="banana")
    with pytest.raises(RuntimeError):
        GaussianMixture(2).predict(np.zeros((1, 2)))

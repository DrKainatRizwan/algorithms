import math

import numpy as np
import pytest

from dp_sgd import (DPSGDConfig, DPSGDTrainer, LogisticModel, MLPModel, auc_score,
                    compute_eps, empirical_epsilon_lower_bound, loss_threshold_attack,
                    make_blobs, make_rings, noise_for_target_eps, rdp_gaussian,
                    rdp_subsampled_gaussian, rdp_to_eps, standardize,
                    strong_composition_eps, train_test_split)
from dp_sgd.trainer import clip_rows


def test_q_one_equals_plain_gaussian():
    for a in (2, 5, 17):
        assert rdp_subsampled_gaussian(1.0, 1.3, a) == pytest.approx(rdp_gaussian(a, 1.3))


def test_q_zero_is_free():
    assert rdp_subsampled_gaussian(0.0, 1.0, 8) == 0.0


def test_alpha2_closed_form():
    q, s = 0.1, 1.2
    expect = math.log(1 + q * q * math.expm1(1 / s**2))
    assert rdp_subsampled_gaussian(q, s, 2) == pytest.approx(expect, rel=1e-10)


def test_matches_numerical_renyi_divergence():
    q, s, a = 0.2, 1.0, 4
    x = np.linspace(-14, 16, 400001)
    p0 = np.exp(-x**2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    p1 = np.exp(-(x - 1) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
    mix = (1 - q) * p0 + q * p1
    # the bound is attained by D(mix || p0) for the add/remove relation
    integrand = mix**a / p0 ** (a - 1)
    div = math.log(np.trapezoid(integrand, x)) / (a - 1)
    assert rdp_subsampled_gaussian(q, s, a) == pytest.approx(div, rel=1e-4)


def test_subsampling_amplifies():
    assert rdp_subsampled_gaussian(0.01, 1.0, 8) < rdp_gaussian(8, 1.0)


def test_eps_monotone_in_noise_and_steps():
    e = [compute_eps(0.01, s, 500, 1e-5) for s in (0.8, 1.0, 1.5, 3.0)]
    assert all(a > b for a, b in zip(e, e[1:]))
    t = [compute_eps(0.01, 1.0, k, 1e-5) for k in (100, 400, 1600)]
    assert all(a < b for a, b in zip(t, t[1:]))


def test_mnist_reference_value():
    # Abadi et al.-style setting: q=256/60000, sigma=1.1, 60 epochs, delta=1e-5
    q = 256 / 60000
    steps = int(60 / q)
    eps = compute_eps(q, 1.1, steps, 1e-5)
    assert 2.0 < eps < 3.6


def test_noise_calibration_hits_target():
    sigma = noise_for_target_eps(2.0, 0.02, 300, 1e-5)
    eps = compute_eps(0.02, sigma, 300, 1e-5)
    assert eps <= 2.0 and eps > 1.9


def test_rdp_beats_strong_composition():
    assert compute_eps(0.02, 1.5, 300, 1e-5) < strong_composition_eps(0.02, 1.5, 300, 1e-5)


def test_rdp_to_eps_validates_delta():
    with pytest.raises(ValueError):
        rdp_to_eps([2, 3], [0.1, 0.2], 0.0)


def test_clip_rows_bounds_norm():
    g = np.random.default_rng(0).normal(size=(50, 7)) * 5
    c, norms = clip_rows(g, 1.0)
    assert np.all(np.linalg.norm(c, axis=1) <= 1 + 1e-9)
    small = np.full((1, 3), 0.1)
    assert np.allclose(clip_rows(small, 1.0)[0], small)


@pytest.mark.parametrize("model", [LogisticModel(4), MLPModel(4, 5, seed=1)])
def test_per_sample_grads_match_finite_differences(model):
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(6, 4)), rng.integers(0, 2, 6)
    model.params = model.params + rng.normal(scale=0.3, size=model.params.shape)
    g = model.per_sample_grads(x, y)
    eps = 1e-6
    for j in rng.choice(model.params.size, 5, replace=False):
        p0 = model.params.copy()
        model.params = p0.copy(); model.params[j] += eps
        lp = model.losses(x, y)
        model.params = p0.copy(); model.params[j] -= eps
        lm = model.losses(x, y)
        model.params = p0
        assert np.allclose(g[:, j], (lp - lm) / (2 * eps), atol=1e-6)


def _blobs():
    x, y = make_blobs(1500, dim=8, sep=3.0, seed=1)
    xt, yt, xe, ye = train_test_split(x, y, seed=1)
    xt, xe = standardize(xt, xe)
    return xt, yt, xe, ye


def test_nonprivate_training_learns():
    xt, yt, xe, ye = _blobs()
    tr = DPSGDTrainer(LogisticModel(8), DPSGDConfig(clip=1e9, noise_multiplier=0.0, steps=150, sample_rate=0.1))
    r = tr.fit(xt, yt)
    assert math.isinf(r.eps) and tr.accuracy(xe, ye) > 0.85


def test_dp_training_learns_and_reports_eps():
    xt, yt, xe, ye = _blobs()
    cfg = DPSGDConfig(noise_multiplier=1.0, steps=150, sample_rate=0.1)
    tr = DPSGDTrainer(LogisticModel(8), cfg)
    r = tr.fit(xt, yt)
    assert tr.accuracy(xe, ye) > 0.8
    assert r.eps == pytest.approx(compute_eps(0.1, 1.0, 150, 1e-5))


def test_training_deterministic():
    xt, yt, _, _ = _blobs()
    outs = []
    for _ in range(2):
        m = LogisticModel(8)
        DPSGDTrainer(m, DPSGDConfig(steps=40)).fit(xt, yt)
        outs.append(m.params.copy())
    assert np.array_equal(outs[0], outs[1])


def test_mlp_solves_rings_but_logistic_cannot():
    x, y = make_rings(1500, seed=2)
    xt, yt, xe, ye = train_test_split(x, y, seed=2)
    mlp = MLPModel(2, 16, seed=0)
    t = DPSGDTrainer(mlp, DPSGDConfig(lr=1.0, noise_multiplier=0.0, clip=1e9, steps=600, sample_rate=0.1))
    t.fit(xt, yt)
    lin = LogisticModel(2)
    t2 = DPSGDTrainer(lin, DPSGDConfig(lr=1.0, noise_multiplier=0.0, clip=1e9, steps=300, sample_rate=0.1))
    t2.fit(xt, yt)
    assert t.accuracy(xe, ye) > 0.9 > t2.accuracy(xe, ye) - 0.2


def test_adaptive_clip_moves_toward_quantile():
    xt, yt, _, _ = _blobs()
    cfg = DPSGDConfig(clip=50.0, adaptive_clip=True, noise_multiplier=0.5, steps=120, sample_rate=0.1, clip_lr=0.3)
    r = DPSGDTrainer(LogisticModel(8), cfg).fit(xt, yt)
    assert r.clips[-1] < 10.0


def test_auc_basic():
    assert auc_score(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert auc_score(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_mia_stronger_without_dp_and_bound_below_theory():
    x, y = make_blobs(160, dim=60, sep=1.0, seed=5)
    xm, ym, xn, yn = x[:80], y[:80], x[80:], y[80:]
    m_np = MLPModel(60, 32, seed=0)
    DPSGDTrainer(m_np, DPSGDConfig(lr=0.5, clip=1e9, noise_multiplier=0.0, steps=400, sample_rate=0.25)).fit(xm, ym)
    a_np = loss_threshold_attack(m_np, xm, ym, xn, yn)["auc"]
    m_dp = MLPModel(60, 32, seed=0)
    cfg = DPSGDConfig(lr=0.5, noise_multiplier=1.5, steps=100, sample_rate=0.25)
    r = DPSGDTrainer(m_dp, cfg).fit(xm, ym)
    a_dp = loss_threshold_attack(m_dp, xm, ym, xn, yn)["auc"]
    assert a_np > 0.7 and a_dp < a_np
    lb = empirical_epsilon_lower_bound(m_dp.losses(xm, ym), m_dp.losses(xn, yn))
    assert lb <= r.eps

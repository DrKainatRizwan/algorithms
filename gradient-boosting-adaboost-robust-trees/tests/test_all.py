import numpy as np
import pytest

from robust_boosting import (
    AdaBoostClassifier,
    GradientBoosting,
    Tree,
    adversarial_training,
    certified_accuracy,
    certified_margin_lower_bound,
    greedy_attack,
    make_blobs,
    make_friedman,
    make_moons,
    make_xor,
    robust_accuracy,
    train_test_split,
)
from robust_boosting.losses import LogisticLoss, sigmoid


def test_tree_recovers_step_function():
    X = np.linspace(0, 1, 100)[:, None]
    y = (X[:, 0] > 0.5).astype(float)
    t = Tree(max_depth=1, reg_lambda=0.0).fit(X, (0 - y)[:, None], np.ones(100))
    assert t.feature[0] == 0 and abs(t.threshold[0] - 0.5) < 0.02
    assert np.allclose(t.predict(X)[:, 0], y)


def test_tree_respects_depth_and_min_samples():
    X, y = make_friedman(200, seed=1)
    t = Tree(max_depth=3, min_samples_leaf=10).fit(X, (-y)[:, None], np.ones(200))
    assert t.depth <= 3
    counts = np.bincount(t.apply(X), minlength=t.n_nodes)
    assert counts[t.feature < 0][counts[t.feature < 0] > 0].min() >= 10


def test_gamma_prunes_splits():
    X, y = make_friedman(100, seed=2)
    t = Tree(max_depth=4, gamma=1e9).fit(X, (-y)[:, None], np.ones(100))
    assert t.n_nodes == 1


def test_logistic_grad_matches_finite_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20).astype(float)
    f = rng.normal(size=20)
    L = LogisticLoss()
    g, h = L.grad_hess(y, f)
    e = 1e-6
    num = np.array([(L.loss(y + 0 * f, f + e * np.eye(20)[i]) - L.loss(y, f - e * np.eye(20)[i])) / (2 * e) * 20 for i in range(20)])
    assert np.allclose(g, num, atol=1e-5)
    assert np.all(h > 0)
    assert np.allclose(sigmoid(np.array([-800.0, 800.0])), [0, 1])


def test_gbm_regression_fits_friedman():
    X, y = make_friedman(400, seed=3)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=3)
    m = GradientBoosting("regression", n_estimators=80, seed=0).fit(Xtr, ytr)
    mse = np.mean((m.predict(Xte) - yte) ** 2)
    assert mse < 0.5 * np.var(yte)
    assert m.history[-1] < m.history[0]


def test_gbm_training_loss_monotone_without_subsampling():
    X, y = make_moons(300, seed=4)
    m = GradientBoosting(n_estimators=30).fit(X, y)
    assert all(b <= a + 1e-9 for a, b in zip(m.history, m.history[1:]))


def test_gbm_classifies_moons_and_is_deterministic():
    X, y = make_moons(500, seed=5)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=5)
    a = GradientBoosting(subsample=0.8, colsample=1.0, seed=7).fit(Xtr, ytr)
    b = GradientBoosting(subsample=0.8, colsample=1.0, seed=7).fit(Xtr, ytr)
    assert np.array_equal(a.decision_function(Xte), b.decision_function(Xte))
    assert np.mean(a.predict(Xte) == yte) > 0.9
    p = a.predict_proba(Xte)
    assert p.min() >= 0 and p.max() <= 1


def test_early_stopping_and_staged():
    X, y = make_moons(400, noise=0.4, seed=6)
    Xtr, Xv, ytr, yv = train_test_split(X, y, seed=6)
    m = GradientBoosting(n_estimators=300, learning_rate=0.4, max_depth=4).fit(
        Xtr, ytr, eval_set=(Xv, yv), early_stopping=5
    )
    assert len(m.trees) < 300
    last = list(m.staged_decision_function(Xv))[-1]
    assert np.allclose(last, m.decision_function(Xv))


def test_feature_importance_finds_informative_features():
    X, y = make_xor(600, d=5, noise=0.02, seed=7)
    m = GradientBoosting(n_estimators=40).fit(X, y)
    imp = m.feature_importance(5)
    assert np.isclose(imp.sum(), 1) and imp[:2].sum() > 0.9


def test_adaboost_multiclass_blobs():
    X, y = make_blobs(450, centers=3, std=0.9, seed=8)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=8)
    m = AdaBoostClassifier(n_estimators=40, max_depth=2).fit(Xtr, ytr)
    assert np.mean(m.predict(Xte) == yte) > 0.85
    assert set(m.predict(Xte)) <= {0, 1, 2}


def test_adaboost_training_error_bound():
    # Freund-Schapire: train error <= prod 2 sqrt(e(1-e)) in the binary case.
    X, y = make_moons(300, noise=0.3, seed=9)
    m = AdaBoostClassifier(n_estimators=30, max_depth=1).fit(X, y)
    bound = np.prod([2 * np.sqrt(e * (1 - e)) for e in m.errors[: len(m.trees)]])
    assert np.mean(m.predict(X) != y) <= bound + 1e-9


def _stump_model():
    X, y = make_xor(400, d=3, noise=0.0, seed=10)
    X2 = X.copy()
    y2 = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)  # additive => stumps suffice
    return AdaBoostClassifier(n_estimators=25, max_depth=1).fit(X2, y2), X2, y2


def test_attack_stays_in_ball_and_hurts():
    X, y = make_moons(300, seed=11)
    m = GradientBoosting(n_estimators=30).fit(X, y)
    Xa = greedy_attack(m, X, y, 0.3)
    assert np.max(np.abs(Xa - X)) <= 0.3 + 1e-9
    assert robust_accuracy(m, X, y, 0.3) < np.mean(m.predict(X) == y)
    assert np.array_equal(greedy_attack(m, X, y, 0.0), X)


def test_stump_attack_is_exact_vs_grid_search():
    m, X, y = _stump_model()
    eps = 0.15
    Xs, ys = X[:12], y[:12]
    Xa = greedy_attack(m, Xs, ys, eps)
    found = (2 * ys - 1) * m.decision_function(Xa)
    g = np.linspace(-eps, eps, 301)
    best = np.full(len(Xs), np.inf)
    for a in g:
        for b in g[::3]:
            P = Xs + np.array([a, b, 0.0])
            best = np.minimum(best, (2 * ys - 1) * m.decision_function(P))
    assert np.all(found <= best + 1e-9)


def test_certificate_is_sound_and_exact_for_stumps():
    m, X, y = _stump_model()
    eps = 0.1
    lb = certified_margin_lower_bound(m, X, y, eps)
    Xa = greedy_attack(m, X, y, eps)
    att = (2 * y - 1) * m.decision_function(Xa)
    assert np.all(lb <= att + 1e-9)
    assert np.allclose(lb, att, atol=1e-6)  # additive model: bound is tight


def test_certificate_sound_for_deep_ensemble():
    X, y = make_moons(300, seed=12)
    m = GradientBoosting(n_estimators=25, max_depth=3).fit(X, y)
    for eps in (0.05, 0.2):
        lb = certified_margin_lower_bound(m, X, y, eps)
        att = (2 * y - 1) * m.decision_function(greedy_attack(m, X, y, eps))
        assert np.all(lb <= att + 1e-9)
        assert certified_accuracy(m, X, y, eps) <= robust_accuracy(m, X, y, eps) + 1e-12
    clean = (2 * y - 1) * m.decision_function(X)
    assert np.allclose(certified_margin_lower_bound(m, X, y, 0.0), clean)


def test_adversarial_training_improves_robustness():
    X, y = make_moons(400, noise=0.15, seed=13)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=13)
    factory = lambda: GradientBoosting(n_estimators=30, max_depth=3)
    std = factory().fit(Xtr, ytr)
    rob = adversarial_training(factory, Xtr, ytr, 0.15, rounds=2)
    assert robust_accuracy(rob, Xte, yte, 0.15) > robust_accuracy(std, Xte, yte, 0.15)


def test_invalid_task_and_multiclass_certificate():
    with pytest.raises(ValueError):
        GradientBoosting(task="ranking")
    X, y = make_blobs(90, seed=1)
    with pytest.raises(ValueError):
        AdaBoostClassifier(5).fit(X, y).tree_leaf_scores()

import numpy as np
import pytest

from machine_unlearning import (
    CertifiedRemover, LiRAAuditor, LogisticObjective, RidgeUnlearner, SISAEnsemble,
    auc, conjugate_gradient, expected_affected_shards, flip_labels, influence_on_loss,
    make_classification, parameter_change, tpr_at_fpr, worst_case_residual_bound,
)


@pytest.fixture(scope="module")
def data():
    return make_classification(300, 8, np.random.default_rng(1))


def test_newton_solver_reaches_stationary_point(data):
    obj = LogisticObjective(1e-2)
    b = np.random.default_rng(2).standard_normal(data.dim)
    w = obj.fit(data, b)
    assert np.linalg.norm(obj.gradient(w, data, b)) < 1e-9


def test_gradient_and_hessian_match_finite_differences(data):
    obj = LogisticObjective(0.05)
    w = np.random.default_rng(3).standard_normal(data.dim)
    E = 1e-5 * np.eye(data.dim)
    g = [(obj.value(w + e, data) - obj.value(w - e, data)) / 2e-5 for e in E]
    H = [(obj.gradient(w + e, data) - obj.gradient(w - e, data)) / 2e-5 for e in E]
    np.testing.assert_allclose(obj.gradient(w, data), g, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(obj.hessian(w, data), H, rtol=1e-5, atol=1e-5)


def test_ridge_downdate_equals_refit():
    rng = np.random.default_rng(4)
    X, y = rng.standard_normal((80, 6)), rng.standard_normal(80)
    model = RidgeUnlearner(X, y, lam=0.5)
    model.forget(X[:7], y[:7])
    model.forget(X[7], y[7])
    np.testing.assert_allclose(model.w, RidgeUnlearner(X[8:], y[8:], 0.5).w, atol=1e-10)


def test_sisa_unlearning_is_identical_to_retraining(data):
    removed = [3, 57, 120, 121]
    model = SISAEnsemble(shards=3, slices=4, epochs=2, seed=5).fit(data)
    model.unlearn(removed)
    fresh = SISAEnsemble(shards=3, slices=4, epochs=2, seed=5)
    fresh.fit(data, removed=tuple(removed))
    np.testing.assert_array_equal(model.weights, fresh.weights)


def test_sisa_only_touches_affected_shard(data):
    model = SISAEnsemble(shards=4, slices=3, epochs=2).fit(data)
    before = model.weights
    victim = int(model.layout[2][2][0])
    cost = model.unlearn([victim])
    changed = np.any(model.weights != before, axis=1)
    assert changed.tolist() == [False, False, True, False]
    assert cost.shards_retrained == 1
    # Only the last stage is replayed: two epochs over the shard minus one point.
    assert cost.gradient_evaluations == 2 * (300 // 4 - 1)


def test_sisa_rejects_bad_requests_without_side_effects(data):
    model = SISAEnsemble(shards=2, slices=2, epochs=1).fit(data)
    model.unlearn([0])
    before = [[part.copy() for part in shard] for shard in model.layout]
    for bad in ([1, 0], [1, 10_000]):
        with pytest.raises(KeyError):
            model.unlearn(bad)
    with pytest.raises(ValueError):
        model.unlearn([2, 2])
    assert 1 not in model.removed
    for old, new in zip(before, model.layout):
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)


def test_expected_affected_shards_matches_simulation():
    rng = np.random.default_rng(6)
    hits = [np.unique(rng.integers(0, 10, size=15)).size for _ in range(4000)]
    assert np.mean(hits) == pytest.approx(expected_affected_shards(10, 15), abs=0.05)


def test_certificate_bounds_true_residual(data):
    remover = CertifiedRemover(data, lam=1e-2, sigma=5.0, seed=7)
    for i in range(10):
        report = remover.remove([i])
        assert not report.retrained
        assert remover.gradient_residual() <= remover.accumulated + 1e-9
        assert report.residual_bound <= worst_case_residual_bound(300 - i, 1e-2)
    assert remover.accumulated <= remover.budget


def test_certified_removal_retrains_when_budget_exhausted(data):
    remover = CertifiedRemover(data, lam=1e-2, sigma=1e-6, seed=8)
    report = remover.remove(list(range(20)))
    assert report.retrained and remover.retrain_count == 1
    assert remover.accumulated == 0.0 and remover.gradient_residual() < 1e-8
    with pytest.raises(ValueError):
        remover.remove([0])


def test_newton_update_approximates_retraining_better_than_influence(data):
    obj = LogisticObjective(1e-2)
    w = obj.fit(data)
    removed = np.argsort(-obj.losses(w, data))[:25]
    truth = obj.fit(data.without(removed)) - w
    err = {
        m: np.linalg.norm(parameter_change(obj, w, data, removed, m) - truth)
        for m in ("influence", "newton")
    }
    assert err["newton"] < err["influence"] < np.linalg.norm(truth)


def test_matrix_free_solve_matches_dense(data):
    obj = LogisticObjective(1e-2)
    w = obj.fit(data)
    np.testing.assert_allclose(
        parameter_change(obj, w, data, np.arange(5), "cg"),
        parameter_change(obj, w, data, np.arange(5), "newton"),
        rtol=1e-7,
    )
    A = np.diag([1.0, 2.0, 5.0])
    np.testing.assert_allclose(conjugate_gradient(lambda v: A @ v, np.ones(3)), [1, 0.5, 0.2])


def test_influence_predicts_leave_one_out_loss(data):
    obj = LogisticObjective(1e-2)
    train, test = data.subset(np.arange(200)), data.subset(np.arange(200, 300))
    w = obj.fit(train)
    predicted = influence_on_loss(obj, w, train, test)
    base = obj.losses(w, test).sum()
    idx = np.arange(0, 200, 8)
    actual = [obj.losses(obj.fit(train.without([i])), test).sum() - base for i in idx]
    assert np.corrcoef(predicted[idx], actual)[0, 1] > 0.99


def test_attack_metrics_on_known_scores():
    members, others = np.array([3.0, 2.0, 1.0]), np.array([2.0, 0.0])
    assert auc(members, others) == pytest.approx(4.5 / 6)
    assert tpr_at_fpr(members, others, 0.0) == pytest.approx(1 / 3)
    assert tpr_at_fpr(members, others, 0.5) == 1.0


def test_audit_detects_members_and_not_retrained_points():
    rng = np.random.default_rng(9)
    base = make_classification(200, 30, rng)
    targets = np.arange(40)
    data = flip_labels(base, targets)
    obj = LogisticObjective(1e-3)
    auditor = LiRAAuditor(data, targets, lambda d, _: obj.fit(d), shadows=32, seed=10)
    held_out = targets[20:]
    # Original model saw all forget points but none of the held-out canaries.
    original = auditor.scores(obj.fit(data.without(held_out)))
    retrained = auditor.scores(obj.fit(data.without(targets)))
    # Calibration against shadow models must beat thresholding raw confidence.
    raw = data.y[targets] * (data.X[targets] @ obj.fit(data.without(held_out)))
    assert auc(original[:20], original[20:]) > 0.8
    assert auc(original[:20], original[20:]) > auc(raw[:20], raw[20:]) + 0.1
    assert 0.25 < auc(retrained[:20], retrained[20:]) < 0.75

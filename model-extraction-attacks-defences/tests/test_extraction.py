import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_extraction import (  # noqa: E402
    DecisionTree, ExtractionDetector, MLP, Oracle, QueryBudgetExceeded, ReLUNet,
    SoftmaxRegression, extract_label_only_linear, extract_relu_network,
    extract_softmax, extract_surrogate, extract_tree, fidelity, make_blobs, noisy,
    reverse_sigmoid, rounded, top1_only, train_mlp,
)
from model_extraction.defences import shapiro_francia  # noqa: E402
from model_extraction.relu_extraction import find_critical_points, recover_neuron  # noqa: E402


@pytest.fixture(scope="module")
def victim_and_test():
    x, y = make_blobs(1500, 5, 3, seed=0)
    test, test_y = make_blobs(1000, 5, 3, seed=1)
    return train_mlp(x, y, 3, epochs=20), test, test_y


def test_oracle_counts_and_enforces_budget():
    oracle = Oracle(lambda x: x.sum(1), budget=5)
    oracle(np.ones((3, 2)))
    oracle(np.ones(2))
    assert oracle.queries == 4
    with pytest.raises(QueryBudgetExceeded):
        oracle(np.ones((2, 2)))
    assert oracle.queries == 4


def test_softmax_extraction_is_exact_with_d_plus_one_queries():
    victim = SoftmaxRegression.random(7, 3, seed=1)
    oracle = Oracle(victim.predict_proba)
    stolen = extract_softmax(oracle, 7)
    x = np.random.default_rng(2).normal(size=(200, 7))
    assert oracle.queries == 8
    np.testing.assert_allclose(stolen.predict_proba(x), victim.predict_proba(x), atol=1e-8)


def test_softmax_extraction_rejects_too_few_queries():
    with pytest.raises(ValueError):
        extract_softmax(Oracle(SoftmaxRegression.random(4, 2, 0).predict_proba), 4, 3)


def test_rounding_degrades_equation_solving():
    victim = SoftmaxRegression.random(6, 3, seed=3)
    x = np.random.default_rng(4).normal(size=(500, 6))

    def error(api):
        stolen = extract_softmax(Oracle(api), 6, 100)
        return np.abs(stolen.predict_proba(x) - victim.predict_proba(x)).mean()

    assert error(rounded(victim.predict_proba, 2)) > 100 * error(victim.predict_proba)


def test_label_only_recovers_hyperplane():
    rng = np.random.default_rng(5)
    w, b = rng.normal(size=9), 0.7
    w_hat, b_hat = extract_label_only_linear(
        Oracle(lambda x: (x @ w + b > 0).astype(int)), 9)
    np.testing.assert_allclose(w_hat, w / np.linalg.norm(w), atol=1e-6)
    assert b_hat == pytest.approx(b / np.linalg.norm(w), abs=1e-6)


def test_critical_points_of_known_network():
    net = ReLUNet(np.array([[1.0], [1.0]]), np.array([-0.5, 1.25]), np.array([2.0, -1.0]))
    points = find_critical_points(Oracle(net), np.zeros(1), np.ones(1), -4.0, 4.0)
    np.testing.assert_allclose(sorted(p[0] for p in points), [-1.25, 0.5], atol=1e-6)


def test_recover_single_neuron_weights():
    w, v = np.array([[1.0, -2.0, 0.5]]), np.array([-3.0])
    net = ReLUNet(w, np.array([0.0]), v)
    x = np.array([2.0, 1.0, 0.0])  # satisfies w.x = 0
    a, beta, sign = recover_neuron(Oracle(net), x)
    expected = np.abs(v[0]) * w[0]
    assert sign == -1.0
    assert min(np.abs(a - expected).max(), np.abs(a + expected).max()) < 1e-7
    assert beta == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_relu_network_is_functionally_equivalent(seed):
    victim = ReLUNet.random(6, 7, seed)
    stolen = extract_relu_network(Oracle(victim), 6, seed=seed)
    x = np.random.default_rng(10).uniform(-2, 2, (2000, 6))
    assert len(stolen.signs) == 7
    assert np.abs(stolen(x) - victim(x)).max() < 1e-4


def test_relu_extraction_reports_failure_in_residual():
    stolen = extract_relu_network(Oracle(ReLUNet.random(5, 12, 0)), 5, max_lines=0)
    assert stolen.residual > 1e-2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tree_extraction_recovers_every_leaf(seed):
    victim = DecisionTree.random(4, 5, seed)
    stolen = extract_tree(Oracle(victim.predict), 4)
    x = np.random.default_rng(11).random((3000, 4))
    assert sorted(stolen.ids) == list(range(victim.n_leaves))
    assert stolen.volume == pytest.approx(1.0, abs=1e-4)
    assert np.mean(stolen.predict(x) == victim.predict(x)) > 0.999


def test_surrogate_uses_exact_budget_and_learns(victim_and_test):
    victim, test, _ = victim_and_test
    oracle = Oracle(victim.predict_proba)
    stolen = extract_surrogate(oracle, 5, 603, "uncertainty")
    assert oracle.queries == 603
    assert fidelity(victim, stolen, test) > 0.8


def test_jacobian_strategy_and_bad_strategy(victim_and_test):
    victim, test, _ = victim_and_test
    stolen = extract_surrogate(Oracle(victim.predict_proba), 5, 400, "jacobian")
    assert fidelity(victim, stolen, test) > 0.6
    with pytest.raises(ValueError):
        extract_surrogate(Oracle(victim.predict_proba), 5, 100, "greedy")


def test_input_gradient_matches_finite_differences():
    model = MLP(4, 6, 3, seed=1)
    x = np.random.default_rng(12).normal(size=(3, 4))
    labels = np.array([0, 1, 2])
    analytic = model.input_gradient(x, labels)
    for j in range(4):
        step = 1e-6 * np.eye(4)[j]
        diff = model.predict_proba(x + step) - model.predict_proba(x - step)
        np.testing.assert_allclose(analytic[:, j], diff[np.arange(3), labels] / 2e-6,
                                   atol=1e-6)


@pytest.mark.parametrize("wrap", [top1_only, lambda f: noisy(f, 0.3),
                                  lambda f: reverse_sigmoid(f)])
def test_defences_preserve_labels(victim_and_test, wrap):
    victim, test, _ = victim_and_test
    out = wrap(victim.predict_proba)(test)
    np.testing.assert_array_equal(out.argmax(1), victim.predict_proba(test).argmax(1))
    np.testing.assert_allclose(out.sum(1), 1.0)


def test_shapiro_francia_separates_distributions():
    rng = np.random.default_rng(13)
    assert shapiro_francia(rng.normal(size=500)) > 0.98
    assert shapiro_francia(rng.exponential(size=500)) < 0.9
    assert shapiro_francia(np.ones(10)) == 0.0


def test_detector_flags_clustered_queries_not_benign():
    rng = np.random.default_rng(14)
    benign = ExtractionDetector()
    benign.observe(rng.normal(size=(400, 8)), np.zeros(400))
    attack = ExtractionDetector()
    seeds = rng.normal(size=(40, 8))
    attack.observe(np.vstack([seeds + 0.01 * k for k in range(10)]), np.zeros(400))
    assert not benign.is_attack()
    assert attack.is_attack()

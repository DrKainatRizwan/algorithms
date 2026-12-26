import numpy as np
import pytest

from blackbox_attacks import (
    MLP, Oracle, QueryBudgetExceeded, RandomisedInputOracle, StatefulDetector,
    StatefulOracle, boundary_attack, dct_basis, evaluate_attack, hopskipjump,
    make_dataset, mi_fgsm, nes_attack, simba_attack, square_attack, train_substitute,
)
from blackbox_attacks.decision import binary_search_boundary, estimate_normal

EPS = 0.15


class Linear:
    """Two-class model with a known boundary ``w . x = b``."""

    def __init__(self, w, b):
        self.w, self.b = np.asarray(w, float), b

    def logits(self, x):
        s = np.atleast_2d(x) @ self.w - self.b
        return np.stack([-s, s], axis=1)


def test_victim_is_accurate(victim):
    model, _, _, xt, yt = victim
    assert model.accuracy(xt, yt) > 0.9


def test_input_gradient_matches_finite_differences():
    model = MLP((6, 7, 3), seed=4)
    x = np.random.default_rng(0).uniform(size=(1, 6))
    y = np.array([2])

    def loss(v):
        z = model.logits(v)[0]
        return np.log(np.exp(z).sum()) - z[2]

    numeric = [(loss(x + 1e-6 * e) - loss(x - 1e-6 * e)) / 2e-6 for e in np.eye(6)]
    assert np.allclose(model.input_gradient(x, y)[0], numeric, atol=1e-6)


def test_oracle_counts_and_enforces_budget():
    oracle = Oracle(Linear([1.0, 0.0], 0.5), budget=5)
    oracle.scores(np.zeros((3, 2)))
    with pytest.raises(QueryBudgetExceeded):
        oracle.labels(np.zeros((3, 2)))
    assert oracle.queries == 3
    assert oracle.labels(np.array([[0.9, 0.0], [0.1, 0.0]])).tolist() == [1, 0]


def test_margin_sign_tracks_correctness():
    oracle = Oracle(Linear([1.0, 1.0], 1.0))
    x = np.array([0.9, 0.9])
    assert oracle.margin(x, 1)[0] > 0 > oracle.margin(x, 0)[0]


def test_dct_basis_is_orthonormal():
    full = dct_basis(8)
    assert np.allclose(full @ full.T, np.eye(64), atol=1e-12)
    assert dct_basis(8, 3).shape == (9, 64)


@pytest.mark.parametrize("attack", [nes_attack, square_attack])
def test_linf_attacks_succeed_within_ball(victim, attack):
    model, cx, cy, _, _ = victim
    summary = evaluate_attack(
        lambda o, x, y, i: attack(o, x, y, EPS, seed=i),
        lambda: Oracle(model, budget=3000), cx, cy,
    )
    assert summary.success_rate >= 0.75
    assert summary.max_linf <= EPS + 1e-12
    for r, y in zip(summary.results, cy):
        assert r.queries <= 3000
        assert np.all((r.x_adv >= 0) & (r.x_adv <= 1))
        assert r.success == (model.predict(r.x_adv)[0] != y)


@pytest.mark.parametrize("basis", [None, dct_basis(12, 6)])
def test_simba_margin_decreases_monotonically(victim, basis):
    model, cx, cy, _, _ = victim
    r = simba_attack(Oracle(model), cx[0], int(cy[0]), step=0.4, basis=basis)
    values = [v for _, v in r.history]
    assert r.success and model.predict(r.x_adv)[0] != cy[0]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_tiny_budget_fails_gracefully(victim):
    model, cx, cy, _, _ = victim
    x, y = cx[0], int(cy[0])
    for r in (
        square_attack(Oracle(model, budget=0), x, y, EPS),
        simba_attack(Oracle(model, budget=2), x, y),
        nes_attack(Oracle(model, budget=2), x, y, EPS),
        hopskipjump(Oracle(model, budget=0), x, y),
        boundary_attack(Oracle(model, budget=0), x, y),
    ):
        assert not r.success and r.queries <= 2


def test_binary_search_lands_on_boundary():
    oracle = Oracle(Linear([1.0, 0.0], 0.5))
    point = binary_search_boundary(
        oracle, np.array([0.1, 0.3]), np.array([0.9, 0.3]), 0, tol=1e-6
    )
    assert 0.5 < point[0] < 0.5 + 1e-5


def test_estimated_normal_aligns_with_true_normal():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(20)
    w /= np.linalg.norm(w)
    x_b = np.full(20, 0.5)
    oracle = Oracle(Linear(w, w @ x_b))
    assert estimate_normal(oracle, x_b, 0, 0.05, 2000, rng) @ w > 0.95


def test_hopskipjump_approaches_optimal_distance_on_linear_model():
    w = np.random.default_rng(1).standard_normal(30)
    w /= np.linalg.norm(w)
    x = np.full(30, 0.5)
    model = Linear(w, w @ x + 0.3)
    r = hopskipjump(Oracle(model), x, 0, x_init=np.clip(x + 0.5 * np.sign(w), 0, 1))
    assert r.success and model.logits(r.x_adv)[0].argmax() == 1
    assert 0.3 - 1e-9 <= r.l2 < 0.33


@pytest.mark.parametrize("attack", [hopskipjump, boundary_attack])
def test_decision_attacks_reduce_distance(victim, attack):
    model, cx, cy, _, _ = victim
    r = attack(Oracle(model, budget=2000), cx[1], int(cy[1]), seed=3)
    assert r.success and model.predict(r.x_adv)[0] != cy[1]
    distances = [d for _, d in r.history]
    assert distances[-1] < 0.8 * distances[0]
    assert r.queries <= 2000


def test_mi_fgsm_white_box_fools_model(victim):
    model, cx, cy, _, _ = victim
    adv = mi_fgsm([model], cx, cy, EPS)
    assert np.abs(adv - cx).max() <= EPS + 1e-12
    assert np.mean(model.predict(adv) != cy) >= 0.75


def test_substitute_agrees_with_victim(victim):
    model, _, _, xt, _ = victim
    seeds, _ = make_dataset(150, seed=5)
    oracle = Oracle(model)
    sub = train_substitute(oracle, seeds, (144, 32, 5), rounds=3)
    assert oracle.queries == 600
    assert np.mean(sub.predict(xt) == model.predict(xt)) > 0.85


def test_detector_flags_attack_but_not_benign_traffic(victim):
    model, cx, cy, xt, _ = victim
    detector = StatefulDetector(k=10)
    detector.calibrate(make_dataset(600, seed=8)[0])
    StatefulOracle(model, detector).labels(xt)
    assert len(detector.detections) <= 2
    detector.reset()
    nes_attack(StatefulOracle(model, detector), cx[0], int(cy[0]), EPS)
    assert detector.detections and detector.detections[0] <= 30


def test_randomised_oracle_is_noisy_only_when_enabled():
    model = Linear([1.0, -1.0], 0.0)
    x = np.array([0.7, 0.2])
    assert np.allclose(
        RandomisedInputOracle(model, 0.0).scores(x), Oracle(model).scores(x)
    )
    noisy = RandomisedInputOracle(model, 0.1)
    assert not np.allclose(noisy.scores(x), noisy.scores(x))


def test_attacks_are_reproducible(victim):
    model, cx, cy, _, _ = victim
    a, b = (square_attack(Oracle(model), cx[2], int(cy[2]), EPS, seed=11) for _ in range(2))
    assert a.queries == b.queries and np.array_equal(a.x_adv, b.x_adv)

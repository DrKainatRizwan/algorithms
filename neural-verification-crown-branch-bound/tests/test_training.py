import numpy as np
import pytest

from relu_verifier import Network, certified_accuracy, make_glyphs, make_moons, train
from relu_verifier.training import ibp_gradients, natural_gradients


@pytest.mark.parametrize("kind", ["natural", "ibp"])
def test_gradients_match_finite_differences(kind):
    net = Network.random((3, 5, 4, 3), 1)
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(6, 3)), rng.integers(0, 3, 6)

    def evaluate():
        if kind == "natural":
            return natural_gradients(net, x, y)[:3]
        return ibp_gradients(net, x, y, 0.07)

    _, dw, db = evaluate()
    for params, grads in ((net.weights, dw), (net.biases, db)):
        for p, g in zip(params, grads):
            for index in list(np.ndindex(p.shape))[::3]:
                old = p[index]
                p[index] = old + 1e-6
                up = evaluate()[0]
                p[index] = old - 1e-6
                down = evaluate()[0]
                p[index] = old
                assert g[index] == pytest.approx((up - down) / 2e-6, abs=1e-5)


def test_certified_training_beats_natural_training():
    x, y = make_moons(400, seed=0)
    xt, yt = make_moons(200, seed=1)
    scores = {}
    for method in ("natural", "ibp"):
        net = Network.random((2, 24, 24, 2), 0)
        history = train(net, x, y, method, epsilon=0.08, epochs=40)
        assert history[-1] < history[0]
        assert (net.forward(xt).argmax(1) == yt).mean() > 0.85
        scores[method] = certified_accuracy(net, xt, yt, 0.08)
    assert scores["ibp"] > scores["natural"] + 0.1


def test_datasets_are_seeded_and_bounded():
    a, b = make_glyphs(50, seed=3), make_glyphs(50, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert a[0].shape == (50, 36) and a[0].min() >= 0 and a[0].max() <= 1


def test_unknown_training_method_is_rejected():
    with pytest.raises(ValueError):
        train(Network.random((2, 3, 2)), np.zeros((2, 2)), np.zeros(2, int), "magic")

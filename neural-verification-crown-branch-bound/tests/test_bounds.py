import numpy as np
import pytest

from relu_verifier import (Network, Spec, backward_bounds, ibp_bounds,
                           intermediate_bounds, lp_relaxation, optimise_bound)

SPEC = Spec(np.array([1.0, -1.0]))


def setup(seed, sizes=(3, 8, 8, 2), radius=0.5):
    net = Network.random(sizes, seed)
    centre = np.random.default_rng(seed).uniform(-0.5, 0.5, sizes[0])
    return net, centre - radius, centre + radius


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("method", ["ibp", "crown"])
def test_intermediate_bounds_contain_sampled_activations(seed, method):
    net, lo, hi = setup(seed)
    bounds = intermediate_bounds(net, lo, hi, method)
    a = np.random.default_rng(1).uniform(lo, hi, (3000, 3))
    for (l, u), w, b in zip(bounds, net.weights, net.biases):
        z = a @ w.T + b
        assert np.all(z >= l - 1e-9) and np.all(z <= u + 1e-9)
        a = np.maximum(z, 0)


def test_crown_is_never_looser_than_ibp():
    for seed in range(5):
        net, lo, hi = setup(seed)
        for (li, ui), (lc, uc) in zip(intermediate_bounds(net, lo, hi, "ibp"),
                                      intermediate_bounds(net, lo, hi, "crown")):
            assert np.all(lc >= li - 1e-9) and np.all(uc <= ui + 1e-9)


def test_bounds_are_exact_on_a_point():
    net, lo, _ = setup(3)
    bounds = intermediate_bounds(net, lo, lo)
    out = optimise_bound(net, SPEC, bounds, lo, lo, iterations=0)
    assert out.lower == pytest.approx(SPEC.value(net, lo))
    assert ibp_bounds(net, lo, lo)[-1][0] == pytest.approx(net.forward(lo))


@pytest.mark.parametrize("seed", range(5))
def test_alpha_crown_sits_between_crown_and_lp(seed):
    net, lo, hi = setup(seed)
    bounds = intermediate_bounds(net, lo, hi)
    crown = optimise_bound(net, SPEC, bounds, lo, hi, iterations=0).lower
    alpha = optimise_bound(net, SPEC, bounds, lo, hi, iterations=80).lower
    lp = lp_relaxation(net, SPEC, lo, hi, bounds).value
    assert crown <= alpha + 1e-9 <= lp + 1e-6
    # With shared intermediate bounds the optimal slopes attain the LP value.
    assert lp - alpha <= 0.25 * (lp - crown) + 1e-3


def test_backward_bound_holds_for_arbitrary_slopes_and_multipliers():
    net, lo, hi = setup(2)
    rng = np.random.default_rng(0)
    splits = [np.zeros(8, dtype=np.int8), np.zeros(8, dtype=np.int8)]
    splits[0][0], splits[0][1] = 1, -1
    bounds = intermediate_bounds(net, lo, hi, splits=splits)
    assert bounds is not None
    x = rng.uniform(lo, hi, (20000, 3))
    z = x @ net.weights[0].T + net.biases[0]
    region = x[(z[:, 0] >= 0) & (z[:, 1] <= 0)]
    assert len(region) > 50
    values = net.forward(region) @ SPEC.c
    for _ in range(10):
        alpha = [rng.uniform(0, 1, 8) for _ in range(2)]
        beta = [rng.uniform(0, 2, 8) for _ in range(2)]
        low = backward_bounds(net, SPEC.c[None], 2, bounds, lo, hi, alpha, beta, splits).lower
        assert low[0] <= values.min() + 1e-9


def test_infeasible_split_is_detected():
    net = Network([np.array([[1.0]]), np.array([[1.0]])], [np.array([5.0]), np.zeros(1)])
    splits = [np.array([-1], dtype=np.int8)]
    assert intermediate_bounds(net, np.array([-1.0]), np.array([1.0]), splits=splits) is None

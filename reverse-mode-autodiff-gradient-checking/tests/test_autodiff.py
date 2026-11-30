import math
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from autodiff_engine import (Tensor, gradcheck, grad, hessian, hessian_vector_product, jacobian,
                             softmax, logsumexp, cross_entropy, mse_loss,
                             binary_cross_entropy_with_logits, gelu, Dual, jvp, gradient_forward,
                             dexp, dlog, dtanh, mlp, SGD, Adam, numerical_gradient)

RNG = np.random.default_rng(0)


def test_simple_polynomial_gradient():
    x = Tensor(3.0, requires_grad=True)
    y = x * x * x + 2 * x
    y.backward()
    assert math.isclose(float(x.grad), 3 * 9 + 2)


def test_reused_node_accumulates():
    x = Tensor(2.0, requires_grad=True)
    y = x * x + x
    y.backward()
    assert math.isclose(float(x.grad), 5.0)


def test_broadcast_add_mul_gradcheck():
    a, b = RNG.normal(size=(4, 3)), RNG.normal(size=(3,))
    ok, errs = gradcheck(lambda a, b: ((a + b) * (a - 2 * b)).sum(), [a, b])
    assert ok, errs


def test_matmul_variants_gradcheck():
    for sa, sb in [((3, 4), (4, 2)), ((4,), (4, 2)), ((3, 4), (4,)), ((2, 3, 4), (4, 5))]:
        a, b = RNG.normal(size=sa), RNG.normal(size=sb)
        ok, errs = gradcheck(lambda a, b: (a @ b).tanh().sum(), [a, b])
        assert ok, (sa, sb, errs)


@pytest.mark.parametrize("op", ["exp", "tanh", "sigmoid", "sqrt", "log"])
def test_elementwise_gradcheck(op):
    x = RNG.uniform(0.5, 2.0, size=(3, 3))
    ok, errs = gradcheck(lambda t: getattr(t, op)().sum(), [x])
    assert ok, errs


def test_relu_and_abs_gradient_away_from_kink():
    x = np.array([-2.0, -0.5, 0.7, 3.0])
    ok, _ = gradcheck(lambda t: (t.relu() * t.abs()).sum(), [x])
    assert ok


def test_reductions_and_shapes():
    x = RNG.normal(size=(3, 4))
    ok, e = gradcheck(lambda t: (t.mean(axis=0) ** 2).sum() + t.T.reshape(2, 6).sum(axis=1).max(), [x])
    assert ok, e


def test_max_ties_share_gradient():
    x = Tensor(np.array([1.0, 3.0, 3.0]), requires_grad=True)
    x.max().backward()
    assert np.allclose(x.grad, [0, 0.5, 0.5])


def test_indexing_scatter_add():
    x = Tensor(np.arange(5.0), requires_grad=True)
    (x[np.array([1, 1, 3])] * 2).sum().backward()
    assert np.allclose(x.grad, [0, 4, 0, 2, 0])


def test_softmax_and_logsumexp_stable():
    z = Tensor(np.array([[1000.0, 1001.0, 999.0]]))
    p = softmax(z).data
    assert np.isclose(p.sum(), 1.0) and np.all(np.isfinite(p))
    assert np.isclose(logsumexp(z, axis=1).data[0], 1001 + math.log(1 + math.exp(-1) + math.exp(-2)))


def test_cross_entropy_gradient_matches_softmax_minus_onehot():
    logits = RNG.normal(size=(5, 4))
    y = np.array([0, 1, 2, 3, 1])
    t = Tensor(logits, requires_grad=True)
    cross_entropy(t, y).backward()
    p = softmax(Tensor(logits)).data
    p[np.arange(5), y] -= 1
    assert np.allclose(t.grad, p / 5, atol=1e-10)


def test_bce_mse_gelu_gradcheck():
    z = RNG.normal(size=(6,))
    y = (RNG.random(6) > 0.5).astype(float)
    assert gradcheck(lambda t: binary_cross_entropy_with_logits(t, y), [z])[0]
    assert gradcheck(lambda t: mse_loss(t, y), [z])[0]
    assert gradcheck(lambda t: gelu(t).sum(), [z])[0]


def test_forward_mode_matches_reverse_mode():
    f_dual = lambda v: dexp(v[0] * v[1]) + dtanh(v[0]) / (v[1] ** 2 + 1) + dlog(v[1] * v[1] + 1)
    f_rev = lambda t: (t[0] * t[1]).exp() + t[0].tanh() / (t[1] ** 2 + 1) + (t[1] * t[1] + 1).log()
    x = [0.3, -0.8]
    assert np.allclose(gradient_forward(f_dual, x), grad(f_rev, np.array(x)), atol=1e-10)
    assert math.isclose(jvp(f_dual, x, [1.0, 0.0]), gradient_forward(f_dual, x)[0])


def test_dual_arithmetic():
    d = Dual(2.0, 1.0)
    r = (d * d + 3 / d) - 1
    assert math.isclose(r.val, 4 + 1.5 - 1) and math.isclose(r.der, 4 - 3 / 4)


def test_hessian_of_quadratic():
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    f = lambda t: (t @ Tensor(A) @ t) * 0.5
    H = hessian(f, np.array([0.3, -0.2]))
    assert np.allclose(H, A, atol=1e-6)
    assert np.allclose(hessian_vector_product(f, np.array([1.0, 1.0]), np.array([1.0, 0.0])), A[:, 0], atol=1e-6)


def test_jacobian():
    M = RNG.normal(size=(3, 2))
    J = jacobian(lambda t: (Tensor(M) @ t).tanh(), np.array([0.1, 0.2]))
    z = M @ np.array([0.1, 0.2])
    assert np.allclose(J, (1 - np.tanh(z) ** 2)[:, None] * M)


def test_deep_graph_no_recursion_error():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert math.isclose(float(x.grad), 1.0001 ** 5000, rel_tol=1e-9)


def test_non_scalar_backward_requires_seed():
    with pytest.raises(ValueError):
        Tensor(np.ones(3), requires_grad=True).backward()


def test_numerical_gradient_quadratic():
    g = numerical_gradient(lambda z: float((z ** 2).sum()), np.array([1.0, -2.0]))
    assert np.allclose(g, [2, -4], atol=1e-6)


def test_mlp_gradcheck_wrt_weights():
    rng = np.random.default_rng(1)
    net = mlp([3, 5, 2], rng)
    X, y = rng.normal(size=(6, 3)), rng.integers(0, 2, 6)
    W = net.parameters()[0]
    loss = lambda w: cross_entropy((Tensor(X) @ w + net.parameters()[1]).tanh() @ net.parameters()[2]
                                   + net.parameters()[3], y)
    ok, e = gradcheck(loss, [W.data])
    assert ok, e


@pytest.mark.parametrize("opt_cls,kw", [(SGD, {"lr": 0.5, "momentum": 0.5}), (Adam, {"lr": 0.05})])
def test_training_learns_xor(opt_cls, kw):
    rng = np.random.default_rng(3)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0])
    net = mlp([2, 8, 2], rng)
    opt = opt_cls(net.parameters(), **kw)
    for _ in range(600):
        net.zero_grad()
        loss = cross_entropy(net(Tensor(X)), y)
        loss.backward()
        opt.step()
    assert (net(Tensor(X)).data.argmax(1) == y).all()

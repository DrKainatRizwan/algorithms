"""Demo: gradient checks, forward vs reverse cost, Hessians and training a classifier."""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from autodiff_engine import (Tensor, gradcheck, hessian, grad, gradient_forward, Dual, dexp, dtanh,
                             cross_entropy, mlp, Adam)

rng = np.random.default_rng(0)

print("== Gradient check (autodiff vs central differences) ==")
cases = {
    "tanh(A@B).sum()": (lambda a, b: (a @ b).tanh().sum(), [rng.normal(size=(8, 6)), rng.normal(size=(6, 4))]),
    "softmax CE": (lambda a: cross_entropy(a, np.arange(8) % 5), [rng.normal(size=(8, 5))]),
    "broadcast mix": (lambda a, b: ((a + b).exp() / (1 + b * b)).mean(), [rng.normal(size=(5, 3)), rng.normal(size=(3,))]),
}
for name, (fn, xs) in cases.items():
    ok, errs = gradcheck(fn, xs)
    print(f"{name:18s} ok={ok} max rel err={max(errs):.2e}")

print("\n== Forward vs reverse mode, n inputs -> scalar ==")
for n in (10, 100, 400):
    w = rng.normal(size=n)
    f_rev = lambda t: ((t * Tensor(w)).tanh()).sum() + (t * t).sum()
    f_fwd = lambda v: sum((dtanh(vi * wi) for vi, wi in zip(v, w)), Dual(0.0)) + sum((vi * vi for vi in v), Dual(0.0))
    x = rng.normal(size=n)
    t0 = time.perf_counter(); gr = grad(f_rev, x); t1 = time.perf_counter()
    gf = np.array(gradient_forward(f_fwd, list(x))); t2 = time.perf_counter()
    print(f"n={n:4d} reverse {1e3*(t1-t0):7.2f} ms | forward {1e3*(t2-t1):8.2f} ms | max diff {np.abs(gr-gf).max():.1e}")

print("\n== Hessian of Rosenbrock at (1,1) ==")
rosen = lambda t: (1 - t[0]) ** 2 + 100 * (t[1] - t[0] ** 2) ** 2
H = hessian(rosen, np.array([1.0, 1.0]))
print(np.round(H, 3), "eigenvalues", np.round(np.linalg.eigvalsh(H), 3))

print("\n== Train MLP on two-spirals-like data ==")
n = 200
th = np.sqrt(rng.random(n)) * 3 * np.pi
r = th / (3 * np.pi)
X = np.concatenate([np.c_[r * np.cos(th), r * np.sin(th)], np.c_[-r * np.cos(th), -r * np.sin(th)]])
X += rng.normal(0, 0.03, X.shape)
y = np.r_[np.zeros(n, int), np.ones(n, int)]
net = mlp([2, 32, 32, 2], rng)
opt = Adam(net.parameters(), lr=0.02)
t0 = time.perf_counter()
for ep in range(301):
    net.zero_grad()
    loss = cross_entropy(net(Tensor(X)), y)
    loss.backward(); opt.step()
    if ep % 100 == 0:
        acc = (net(Tensor(X)).data.argmax(1) == y).mean()
        print(f"epoch {ep:3d} loss {loss.item():.4f} acc {acc:.3f}")
print(f"training time {time.perf_counter()-t0:.2f}s")

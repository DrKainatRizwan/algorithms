"""Demo: privacy/utility trade-off, accounting comparison and membership-inference audit."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dp_sgd import *

t0 = time.time()
print("== 1. Accounting: eps after T steps (q=0.01, delta=1e-5) ==")
print(f"{'sigma':>6} {'steps':>6} {'RDP eps':>9} {'strong comp. eps':>17}")
for s in (0.8, 1.1, 2.0):
    for T in (200, 1000):
        print(f"{s:6.1f} {T:6d} {compute_eps(0.01, s, T, 1e-5):9.3f} {strong_composition_eps(0.01, s, T, 1e-5):17.2f}")
q = 256 / 60000
print(f"MNIST-style (q=256/60000, sigma=1.1, 60 epochs): eps = {compute_eps(q, 1.1, int(60/q), 1e-5):.3f}")

print("\n== 2. Utility vs target epsilon (rings, MLP, 600 steps, q=0.1) ==")
x, y = make_rings(4000, seed=7)
xt, yt, xe, ye = train_test_split(x, y, seed=7)
base = DPSGDTrainer(MLPModel(2, 16, seed=0), DPSGDConfig(lr=1.0, clip=1e9, noise_multiplier=0.0, steps=600, sample_rate=0.1))
base.fit(xt, yt)
print(f"non-private          test acc = {base.accuracy(xe, ye):.3f}")
for eps in (0.5, 1.0, 2.0, 5.0, 10.0):
    sig = noise_for_target_eps(eps, 0.1, 600, 1e-5)
    tr = DPSGDTrainer(MLPModel(2, 16, seed=0), DPSGDConfig(lr=1.0, clip=1.0, noise_multiplier=sig, steps=600, sample_rate=0.1))
    r = tr.fit(xt, yt)
    print(f"target eps={eps:5.1f} sigma={sig:5.2f} achieved eps={r.eps:5.2f} test acc = {tr.accuracy(xe, ye):.3f}")

print("\n== 3. Membership-inference audit (60-d blobs, 80 members) ==")
xb, yb = make_blobs(160, dim=60, sep=1.0, seed=5)
xm, ym, xn, yn = xb[:80], yb[:80], xb[80:], yb[80:]
for name, cfg in [("non-private", DPSGDConfig(lr=0.5, clip=1e9, noise_multiplier=0.0, steps=400, sample_rate=0.25)),
                  ("DP sigma=1.5", DPSGDConfig(lr=0.5, noise_multiplier=1.5, steps=100, sample_rate=0.25))]:
    m = MLPModel(60, 32, seed=0)
    r = DPSGDTrainer(m, cfg).fit(xm, ym)
    a = loss_threshold_attack(m, xm, ym, xn, yn)
    lb = empirical_epsilon_lower_bound(m.losses(xm, ym), m.losses(xn, yn))
    print(f"{name:13s} theory eps={r.eps:8.2f} attack AUC={a['auc']:.3f} advantage={a['advantage']:.3f} empirical eps >= {lb:.2f}")
print(f"\nDone in {time.time()-t0:.1f}s")

"""Compare exact KRR, Nystrom KRR and random Fourier features on a synthetic task."""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from scalable_kernels import (KernelRidge, NystromKRR, RandomFourierKRR, rbf_kernel,
                              make_regression_data, train_test_split, rmse,
                              median_bandwidth, solve_krr_pcg)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


X, y, _ = make_regression_data(2000, d=5, noise=0.1, seed=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, 0.25, seed=1)
gamma = 0.3
print(f"n_train={len(Xtr)} n_test={len(Xte)} gamma={gamma} (median heuristic: {median_bandwidth(Xtr):.3f})")

m, t = timed(lambda: KernelRidge(1e-4, gamma=gamma).fit(Xtr, ytr))
print(f"{'exact':<28} rmse={rmse(m.predict(Xte), yte):.4f} fit={t:.3f}s")

for k in (20, 50, 100, 200):
    for meth in ("uniform", "leverage"):
        m, t = timed(lambda: NystromKRR(k, 1e-4, gamma, meth, seed=0).fit(Xtr, ytr))
        print(f"{'nystrom-' + meth + f' m={k}':<28} rmse={rmse(m.predict(Xte), yte):.4f} fit={t:.3f}s")

for D in (50, 200, 800):
    for orth in (False, True):
        m, t = timed(lambda: RandomFourierKRR(D, 1e-4, gamma, orth, seed=0).fit(Xtr, ytr))
        tag = "rff-orth" if orth else "rff"
        print(f"{tag + f' D={D}':<28} rmse={rmse(m.predict(Xte), yte):.4f} fit={t:.3f}s")

K = rbf_kernel(Xtr, gamma=gamma)
yc = ytr - ytr.mean()
for rank in (0, 100):
    _, it, _ = solve_krr_pcg(K, yc, 1e-4, rank=rank, tol=1e-6, max_iter=3000)
    print(f"CG preconditioner rank={rank:<3} iterations to 1e-6: {it}")

"""Demo: FW variants vs projected gradient, sparse regression, matrix completion."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from frank_wolfe import (Simplex, L1Ball, NuclearBall, LeastSquares, MatrixCompletion,
                         frank_wolfe, away_step_fw, pairwise_fw, project_simplex,
                         projected_gradient)
from frank_wolfe.diagnostics import (random_quadratic, sparse_regression,
                                     low_rank_observations, nnz, empirical_rate)

print("== 1. Quadratic on the simplex (n=30), suboptimality after k iterations")
f, L = random_quadratic(30, 0.2, seed=1)
dom = Simplex()
fstar = pairwise_fw(f, dom, 30, iters=5000).values[-1]
t = time.perf_counter(); pg, h = projected_gradient(f, project_simplex, dom.start(30), L, 200)
tpg = time.perf_counter() - t
runs = {
    "FW (open 2/(k+2))": frank_wolfe(f, dom, dom.start(30), iters=200, step="open"),
    "FW (line search)": frank_wolfe(f, dom, dom.start(30), iters=200),
    "Away-step FW": away_step_fw(f, dom, 30, iters=200),
    "Pairwise FW": pairwise_fw(f, dom, 30, iters=200),
}
print(f"{'method':<20}{'k=10':>11}{'k=50':>11}{'k=200':>11}{'final gap':>12}{'atoms':>7}")
for name, r in runs.items():
    v = lambda k: max(r.values[min(k, len(r.values) - 1)] - fstar, 0)
    print(f"{name:<20}{v(10):11.2e}{v(50):11.2e}{v(199):11.2e}{r.gaps[-1]:12.2e}{r.active:7d}")
print(f"{'Projected gradient':<20}{h[10]-fstar:11.2e}{h[50]-fstar:11.2e}{h[200]-fstar:11.2e}  ({tpg*1e3:.1f} ms)")
print("empirical open-step slope:", round(empirical_rate(runs['FW (open 2/(k+2))'].values, fstar), 2))

print("\n== 2. Sparse regression on the l1 ball (m=100, n=60, 4 nonzeros)")
a, y, w = sparse_regression(100, 60, 4, seed=2)
r = away_step_fw(LeastSquares(a, y), L1Ball(1.0), 60, iters=500)
print("true support:", sorted(np.nonzero(w)[0].tolist()))
print("recovered   :", sorted(np.argsort(-np.abs(r.x))[:4].tolist()))
print(f"l2 error {np.linalg.norm(r.x - w):.4f}, nonzeros {nnz(r.x, 1e-6)}, atoms {r.active}")

print("\n== 3. Low-rank matrix completion (40x30, rank 3, 40% observed)")
m, rows, cols, vals = low_rank_observations(40, 30, 3, 0.4, seed=3)
obj = MatrixCompletion(m.shape, rows, cols, vals)
tau = 1.1 * np.linalg.svd(m, compute_uv=False).sum()
r = frank_wolfe(obj, NuclearBall(tau), np.zeros(m.shape), iters=150)
mask = np.ones(m.shape, bool); mask[rows, cols] = False
rmse = np.sqrt(np.mean((r.x[mask] - m[mask]) ** 2))
print(f"train loss {r.values[0]:.4f} -> {r.values[-1]:.5f}; held-out RMSE {rmse:.4f} "
      f"(signal std {m.std():.3f}); rank of iterate {nnz(r.x, 1e-8)}")

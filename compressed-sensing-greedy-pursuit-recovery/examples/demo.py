"""Compare sparse recovery algorithms on random compressed-sensing problems."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sparse_recovery import *

n, k = 256, 10
rng = np.random.default_rng(0)
A = gaussian_matrix(100, n, rng)
mu = mutual_coherence(A)
print(f"m=100 n={n} k={k}  coherence={mu:.3f} (Welch {welch_bound(100, n):.3f}), "
      f"coherence-guaranteed k={exact_recovery_coherence_bound(mu)}")
print(f"estimated delta_{k} >= {estimate_rip_constant(A, k, rng, trials=300):.3f}\n")

solvers = {
    "OMP": lambda A, y, k: omp(A, y, k),
    "CoSaMP": cosamp,
    "SubspacePursuit": subspace_pursuit,
    "IHT": lambda A, y, k: iht(A, y, k, max_iter=1000),
    "NIHT": normalized_iht,
    "BasisPursuit": lambda A, y, k: basis_pursuit(A, y, max_iter=2000),
}
x = random_sparse_signal(n, k, rng)
y = measure(A, x, 0.01, np.random.default_rng(1))
print("Noisy recovery (sigma=0.01):")
for name, f in solvers.items():
    t = time.perf_counter(); r = f(A, y, k); dt = time.perf_counter() - t
    print(f"  {name:16s} rel.err={relative_error(r.x, x):.4f}  iters={r.iterations:4d}  {dt*1000:7.1f} ms")

print("\nSuccess rate vs sparsity (m=64, n=128, 10 trials):")
print("   k   " + "  ".join(f"{s:>9s}" for s in ["OMP", "CoSaMP", "SP", "BP"]))
for kk in (4, 8, 12, 16, 20):
    row = [success_rate(f, gaussian_matrix, 64, 128, kk, 10, seed=3)
           for f in (solvers["OMP"], cosamp, subspace_pursuit, solvers["BasisPursuit"])]
    print(f"  {kk:2d}   " + "  ".join(f"{v:9.1f}" for v in row))

print("\nPhase transition grid for OMP (n=100, rows rho=k/m, cols delta=m/n, 6 trials):")
deltas = [0.2, 0.3, 0.4, 0.5, 0.6]; rhos = [0.1, 0.2, 0.3, 0.4, 0.5]
g = phase_transition_grid(solvers["OMP"], gaussian_matrix, 100, deltas, rhos, 6)
print("  rho\\delta " + " ".join(f"{d:5.1f}" for d in deltas))
for r, row in zip(rhos, g):
    print(f"  {r:8.1f}  " + " ".join(f"{v:5.2f}" for v in row))

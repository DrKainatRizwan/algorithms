"""Compare derivative-free solvers on classic test problems."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from derivative_free import SOLVERS, format_table, run_benchmark
from derivative_free.functions import l1_norm, noisy, rosenbrock, sphere

print("Final objective value after a 4000-evaluation budget")
res = run_benchmark(4000)
print(format_table(res))

print("\nEvaluations used / distance to minimiser (rosenbrock4)")
for s, (fv, nfev, dist) in res["rosenbrock4"].items():
    print(f"  {s:<13} nfev={nfev:<5} dist={dist:.2e}")

print("\nNon-smooth L1 norm in 4-D (budget 3000)")
x0 = np.array([1.5, -2.0, 0.7, 1.1])
for s, run in SOLVERS.items():
    r = run(l1_norm, x0, 3000)
    print(f"  {s:<13} f={r.fun:.2e} nfev={r.nfev}")

print("\nNoisy sphere (sigma=1e-3), 3-D, budget 1500")
for s, run in SOLVERS.items():
    r = run(noisy(sphere, 1e-3, 0), np.full(3, 2.0), 1500)
    print(f"  {s:<13} true f={sphere(r.x):.2e}")

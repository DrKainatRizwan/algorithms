"""Demo: empirical approximation ratios against exact optima."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from approx_suite import *
from approx_suite.analysis import graham_worst_case, lpt_worst_case, random_items


def main() -> None:
    t0 = time.time()
    print("== Empirical ratios vs exact optimum (12 items, 60 trials, 3 machines) ==")
    for name, r in sorted(ratio_study(12, 60, seed=0).items()):
        print(f"{name:18s} mean={r.mean:.4f} worst={r.worst:.4f}")

    print("\n== Tight worst-case families ==")
    for m in (2, 3, 4):
        j = graham_worst_case(m)
        print(f"list scheduling m={m}: {makespan(j, list_scheduling(j, m)):.0f} vs OPT {m} "
              f"(bound {2 - 1 / m:.3f})")
    for m in (2, 3):
        j = lpt_worst_case(m)
        print(f"LPT m={m}: {makespan(j, lpt(j, m)):.0f} vs OPT {optimal_makespan(j, m):.0f}")

    print("\n== Large bin packing (n=20000) ==")
    rng = random.Random(1)
    items = random_items(20000, rng)
    lb = lower_bound_l2(items)
    for f in (next_fit, first_fit, best_fit_decreasing, first_fit_decreasing):
        s = time.time()
        k = len(f(items))
        print(f"{f.__name__:22s} bins={k} (L2 bound {lb}) {time.time() - s:.2f}s")

    print("\n== Knapsack FPTAS ==")
    rng = random.Random(2)
    v = [rng.randint(10, 1000) for _ in range(25)]
    w = [rng.randint(5, 60) for _ in range(25)]
    opt, _ = knapsack_exact(v, w, 200)
    print(f"exact={opt} greedy={knapsack_greedy(v, w, 200)[0]}")
    for eps in (0.5, 0.2, 0.05):
        val, _ = knapsack_fptas(v, w, 200, eps)
        print(f"eps={eps}: {val} ({val / opt:.4f} of OPT)")
    print(f"\nfinished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

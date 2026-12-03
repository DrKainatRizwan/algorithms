"""Compare the three min-cost flow algorithms on assorted instances."""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from min_cost_flow import (assignment_from_flow, assignment_problem,
                           brute_force_assignment, cycle_canceling, is_optimal,
                           min_cost_max_flow, network_simplex,
                           random_cyclic_problem, random_dag_problem, ssp,
                           transportation_problem)


def timed(fn, *a):
    t = time.perf_counter()
    r = fn(*a)
    return r, (time.perf_counter() - t) * 1000


print("== Assignment (8x8) vs permutation search ==")
rng = random.Random(7)
cost = [[rng.randint(1, 50) for _ in range(8)] for _ in range(8)]
r = network_simplex.solve(assignment_problem(cost))
print("network simplex:", r.cost, "brute force:", brute_force_assignment(cost),
      "jobs:", assignment_from_flow(r.flow, 8))

print("\n== Transportation: 2 warehouses -> 3 stores ==")
tp = transportation_problem([20, 30], [10, 25, 15], [[8, 6, 10], [9, 12, 13]])
r = ssp.solve(tp)
print("optimal cost:", r.cost, "shipments:", r.flow)

print("\n== Min-cost max-flow ==")
arcs = [(0, 1, 3, 1), (0, 2, 2, 2), (1, 3, 2, 3), (2, 3, 3, 1), (1, 2, 1, 1)]
print("(value, cost) =", min_cost_max_flow(4, arcs, 0, 3)[:2])

solvers = [("ssp", ssp.solve),
           ("cycle-cancel", cycle_canceling.solve),
           ("cycle-cancel (min-mean)", lambda p: cycle_canceling.solve(p, "min_mean")),
           ("simplex (dantzig)", network_simplex.solve),
           ("simplex (first)", lambda p: network_simplex.solve(p, "first"))]

for title, make in [
    ("random cyclic, n=40 m=200", lambda s: random_cyclic_problem(s, 40, 200)),
    ("random DAG with negative costs, n=40", lambda s: random_dag_problem(s, 40, 0.25)),
]:
    print(f"\n== {title} (mean of 3 seeds) ==")
    print(f"{'solver':26}{'cost':>8}{'iters':>8}{'ms':>9}  optimal")
    for name, fn in solvers:
        cs, its, ms, ok = 0, 0, 0.0, True
        for seed in range(3):
            p = make(seed)
            r, t = timed(fn, p)
            cs += r.cost; its += r.iterations; ms += t
            ok &= is_optimal(p, r.flow)
        print(f"{name:26}{cs:>8}{its / 3:>8.0f}{ms / 3:>9.1f}  {ok}")

"""Sensor placement, data summarisation, max-cut and matroid experiments."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import submodular_opt as so  # noqa: E402


def timed(call):
    start = time.perf_counter()
    result = call()
    return result, 1000 * (time.perf_counter() - start)


def exemplar_selection() -> None:
    rng = np.random.default_rng(0)
    centres = rng.random((20, 2)) * 10
    points = centres[rng.integers(20, size=2000)] + rng.normal(0, 0.4, (2000, 2))
    f = so.FacilityLocation(so.rbf_similarity(points, 0.8))
    k = 30
    print(f"1) Exemplar selection (facility location, n=2000, k={k})")
    print(f"   {'method':<20}{'value':>9}{'queries':>10}{'ms':>9}")
    runs = [("greedy", lambda: so.greedy(f, k)),
            ("lazy greedy", lambda: so.lazy_greedy(f, k)),
            ("stochastic greedy", lambda: so.stochastic_greedy(f, k, 0.1)),
            ("threshold greedy", lambda: so.threshold_greedy(f, k, 0.1)),
            ("sieve-streaming", lambda: so.sieve_streaming(f, k, eps=0.2)[0]),
            ("GreeDi (8 machines)", lambda: so.greedi(f, k, 8))]
    best = None
    for name, call in runs:
        result, ms = timed(call)
        best = best or result
        print(f"   {name:<20}{result.value:>9.1f}{result.queries:>10}{ms:>9.0f}")
    bound = so.upper_bound(f, best.selected, k)
    print(f"   certified: greedy >= {best.value / bound:.3f} x OPT\n")


def sensor_placement() -> None:
    grid = np.array([(a, b) for a in np.linspace(0, 1, 5)
                     for b in np.linspace(0, 1, 4)])
    f = so.LogDeterminant(so.rbf_similarity(grid, 0.25), noise=0.1)
    greedy, exact = so.lazy_greedy(f, 5), so.brute_force(f, 5)
    print("2) Sensor placement (log-det information gain, n=20, k=5)")
    print(f"   greedy {greedy.value:.4f}  optimum {exact.value:.4f}  "
          f"ratio {greedy.value / exact.value:.4f}  "
          f"curvature {so.total_curvature(f):.3f}\n")


def max_cut() -> None:
    f = so.random_graph_cut(16, 0.4, seed=3)
    opt = so.brute_force(f, 16).value
    print("3) Non-monotone: weighted max-cut on 16 vertices (ratio to optimum)")
    print(f"   double greedy, deterministic  "
          f"{so.double_greedy(f, randomized=False).value / opt:.3f}")
    mean = np.mean([so.double_greedy(f, seed=s).value for s in range(50)])
    print(f"   double greedy, randomised     {mean / opt:.3f}  (mean of 50)")
    print(f"   local search                  {so.local_search(f).value / opt:.3f}")
    half = so.brute_force(f, 4).value
    mean = np.mean([so.random_greedy(f, 4, s).value for s in range(50)])
    print(f"   random greedy, k=4            {mean / half:.3f}  (mean of 50)\n")


def matroid_experiment() -> None:
    f = so.random_coverage(18, 80, 0.1, seed=11)
    matroid = so.PartitionMatroid([i % 3 for i in range(18)], [2, 2, 2])
    opt = so.brute_force(f, 6, matroid).value
    x = so.continuous_greedy(f, matroid, steps=40)
    rounded = so.pipage_round(f, matroid, x)
    print("4) Partition matroid (weighted coverage, n=18, rank 6)")
    print(f"   discrete greedy     {so.matroid_greedy(f, matroid).value / opt:.3f}")
    print(f"   continuous greedy F {f.multilinear(x) / opt:.3f}")
    print(f"   after pipage        {f.value(rounded) / opt:.3f}\n")


def budgeted() -> None:
    f = so.random_coverage(30, 120, 0.05, seed=5)
    costs = 1.0 + f.incidence.sum(axis=1) ** 0.8
    print("5) Knapsack-constrained coverage (n=30, budget 30)")
    for label, size in (("ratio greedy + singleton", 0), ("3-element enumeration", 3)):
        result, ms = timed(lambda: so.knapsack_greedy(f, costs, 30.0, size))
        print(f"   {label:<26}value {result.value:6.1f}  "
              f"cost {costs[result.selected].sum():5.2f}  {ms:6.0f} ms")


if __name__ == "__main__":
    exemplar_selection()
    sensor_placement()
    max_cut()
    matroid_experiment()
    budgeted()

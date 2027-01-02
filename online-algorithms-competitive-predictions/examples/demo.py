"""Measured competitive ratios for every algorithm family in the package."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from online_competitive import kserver as ks  # noqa: E402
from online_competitive import matching as mt  # noqa: E402
from online_competitive import paging as pg  # noqa: E402
from online_competitive import selection as sl  # noqa: E402
from online_competitive import ski_rental as ski  # noqa: E402


def ski_demo() -> None:
    b = 100
    print(f"== Ski rental (b={b}) ==")
    print(f"worst case: break-even {ski.worst_ratio(ski.break_even(b), b):.4f}, "
          f"randomised {ski.worst_ratio(ski.randomized(b), b):.4f}")
    print("mean ratio with noisy predictions (lam=0.5)")
    print(f"{'sigma':>7} {'determ.':>8} {'random.':>8}")
    for sigma in (0, 25, 100, 400):
        row = [ski.evaluate_with_noise(b, 0.5, sigma, 2000, np.random.default_rng(0), r)
               for r in (False, True)]
        print(f"{sigma:>7} {row[0]:>8.3f} {row[1]:>8.3f}")


def paging_demo() -> None:
    k = 10
    rng = np.random.default_rng(1)
    seq = pg.zipf_requests(20000, 50, 0.9, rng, drift=2000)
    opt = pg.belady(seq, k)
    print(f"\n== Paging (k={k}, 20000 drifting Zipf requests, OPT={opt} faults) ==")
    print("faults / OPT")
    for name, policy in (("LRU", pg.LRU(k)), ("FIFO", pg.FIFO(k)), ("Marker", pg.Marker(k, rng))):
        print(f"  {name:<8} {pg.run(policy, seq) / opt:.3f}")
    print(f"{'noise':>7} {'blind':>7} {'pred.marker':>12} {'follow-better':>14}")
    cases = [(str(s), pg.noisy_predictions(seq, s, rng)) for s in (0.0, 0.5, 1.0, 3.0)]
    cases.append(("inverse", [-float(v) for v in pg.next_arrivals(seq)]))
    for label, pred in cases:
        policies = (pg.BlindOracle(k, pred), pg.PredictiveMarker(k, pred, rng),
                    pg.FollowTheBetter(k, pg.LRU(k), pg.BlindOracle(k, pred)))
        a, b, c = (pg.run(p, seq) / opt for p in policies)
        print(f"{label:>7} {a:>7.3f} {b:>12.3f} {c:>14.3f}")


def kserver_demo() -> None:
    rng = np.random.default_rng(2)
    coords = np.sort(rng.random(12)) * 100
    dist = ks.line_metric(coords)
    start = [0, 5, 11]
    requests = rng.integers(0, 12, 2000).tolist()
    opt = ks.offline_optimum(dist, start, requests)
    print(f"\n== 3-server on a 12-point line (2000 uniform requests, OPT={opt:.0f}) ==")
    print(f"  work function   {ks.work_function_algorithm(dist, start, requests) / opt:.3f}")
    print(f"  double coverage {ks.double_coverage(coords, start, requests) / opt:.3f}")
    print(f"  greedy          {ks.greedy(dist, start, requests) / opt:.3f}")
    coords = [0.0, 1.0, 10.0]
    dist = ks.line_metric(coords)
    requests = [1, 0] * 500
    opt = ks.offline_optimum(dist, [0, 2], requests)
    print(f"alternating trap: greedy {ks.greedy(dist, [0, 2], requests) / opt:.1f}, "
          f"double coverage {ks.double_coverage(coords, [0, 2], requests) / opt:.2f}")


def selection_demo() -> None:
    rng = np.random.default_rng(3)
    n = 1000
    r = sl.best_cutoff(n)
    print(f"\n== Stopping and search ==\nsecretary n={n}: cutoff {r}, "
          f"success {sl.secretary_success(n, r):.4f} (1/e = {1 / math.e:.4f})")
    for k in (1, 4, 16, 64):
        total = 0.0
        for _ in range(300):
            values = rng.permutation(1000).tolist()
            total += sum(values[i] for i in sl.multiple_choice(values, k, rng))
        print(f"  {k:>2}-choice secretary value ratio "
              f"{total / 300 / sum(range(1000 - k, 1000)):.3f}")
    dists = [(rng.random(4) * (i + 1), rng.dirichlet(np.ones(4))) for i in range(10)]
    prophet = sl.expected_max(dists)
    print(f"prophet (10 variables): half-max threshold "
          f"{sl.threshold_value(dists, prophet / 2) / prophet:.3f}, "
          f"backward induction {sl.optimal_stopping_value(dists) / prophet:.3f}")
    prices = np.linspace(1, 16, 5000).tolist()
    print(f"one-way trading, prices in [1,16]: bound {sl.trading_ratio(1, 16):.3f}, "
          f"rising market {16 / sl.one_way_trading(prices, 1, 16):.3f}")


def matching_demo() -> None:
    rng = np.random.default_rng(4)
    n = 300
    graph = mt.upper_triangular(n, rng)
    print(f"\n== Online matching, upper-triangular n={n} (1-1/e = {1 - 1 / math.e:.3f}) ==")
    print(f"  RANKING       {np.mean([mt.ranking(graph, n, rng) for _ in range(30)]) / n:.3f}")
    print(f"  random greedy {np.mean([mt.random_greedy(graph, rng) for _ in range(30)]) / n:.3f}")
    print(f"  water filling {mt.water_filling(graph, n) / n:.3f}")
    queries, budgets = mt.adwords_triangular(20, 100)
    for rule in ("greedy", "msvv"):
        print(f"  AdWords {rule:<6} {mt.adwords(queries, budgets, rule) / sum(budgets):.3f}")


if __name__ == "__main__":
    ski_demo()
    paging_demo()
    kserver_demo()
    selection_demo()
    matching_demo()

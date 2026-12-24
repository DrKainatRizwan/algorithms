"""Train three classifiers, then compare incomplete and complete verifiers."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relu_verifier import (Network, Spec, certified_accuracy, exact_minimum,  # noqa: E402
                           intermediate_bounds, lp_relaxation, make_glyphs,
                           optimise_bound, pgd_attack, robustness_specs, train,
                           verify, verify_input_split, verify_robustness)

EPS = 0.22


def bound_tightness() -> None:
    print("== Lower bounds on one margin (random 4-16-16-2 network, box radius 0.3) ==")
    net = Network.random((4, 16, 16, 2), seed=7)
    spec = Spec(np.array([1.0, -1.0]))
    lo, hi = -0.3 * np.ones(4), 0.3 * np.ones(4)
    rows = []
    for name, method, iterations in (("IBP intermediates + CROWN", "ibp", 0),
                                     ("CROWN", "crown", 0),
                                     ("alpha-CROWN (60 it)", "crown", 60)):
        t = time.perf_counter()
        bounds = intermediate_bounds(net, lo, hi, method)
        value = optimise_bound(net, spec, bounds, lo, hi, iterations=iterations).lower
        rows.append((name, value, time.perf_counter() - t))
    t = time.perf_counter()
    lp = lp_relaxation(net, spec, lo, hi, intermediate_bounds(net, lo, hi)).value
    rows.append(("triangle LP", lp, time.perf_counter() - t))
    t = time.perf_counter()
    minimum, _, solved = exact_minimum(net, spec, lo, hi)
    rows.append((f"exact ({solved} LPs)", minimum, time.perf_counter() - t))
    t = time.perf_counter()
    rows.append(("PGD (upper bound)", pgd_attack(net, spec, lo, hi)[0], time.perf_counter() - t))
    for name, value, seconds in rows:
        print(f"  {name:28s} {value:9.4f}   {seconds * 1000:8.1f} ms")

    print("\n== Branch-and-bound on a tight property (true minimum = +0.01) ==")
    tight = Spec(spec.c, 0.01 - minimum)
    for name, run in (
            ("ReLU split, babsr", lambda: verify(net, tight, lo, hi, attack=False)),
            ("ReLU split, width", lambda: verify(net, tight, lo, hi, heuristic="width")),
            ("ReLU split, random", lambda: verify(net, tight, lo, hi, heuristic="random")),
            ("input split", lambda: verify_input_split(net, tight, lo, hi))):
        t = time.perf_counter()
        r = run()
        print(f"  {name:20s} {r.status:9s} nodes={r.nodes:5d} LPs={r.lp_calls:3d} "
              f"time={time.perf_counter() - t:5.2f}s")


def robustness_study() -> None:
    print(f"\n== Glyph classifiers (36-24-24-3), l-inf radius {EPS} ==")
    x, y = make_glyphs(600, noise=0.3, seed=0)
    xt, yt = make_glyphs(200, noise=0.3, seed=1)
    print("  clean / IBP-certified use 200 test points; the last four columns use the first 20.")
    print(f"  {'training':8s} {'clean':>6s} {'IBP cert':>9s} | {'CROWN':>5s} {'BaB':>4s} "
          f"{'falsified':>9s} {'unknown':>7s}")
    for method in ("natural", "pgd", "ibp"):
        net = Network.random((36, 24, 24, 3), seed=0)
        train(net, x, y, method, epsilon=EPS, epochs=30)
        clean = (net.forward(xt).argmax(1) == yt).mean()
        counts = {"verified": 0, "falsified": 0, "unknown": 0}
        crown = 0
        for xi, yi in zip(xt[:20], yt[:20]):
            lo, hi = np.clip(xi - EPS, 0, 1), np.clip(xi + EPS, 0, 1)
            bounds = intermediate_bounds(net, lo, hi)
            crown += all(optimise_bound(net, s, bounds, lo, hi, iterations=0).lower > 0
                         for s in robustness_specs(int(yi), 3))
            r = verify_robustness(net, xi, int(yi), EPS, clip=(0, 1),
                                  max_nodes=60, iterations=10)
            counts[r.status] += 1
        print(f"  {method:8s} {clean:6.3f} {certified_accuracy(net, xt, yt, EPS):9.3f} |"
              f" {crown:5d} {counts['verified']:4d} {counts['falsified']:9d} "
              f"{counts['unknown']:7d}")


if __name__ == "__main__":
    start = time.perf_counter()
    bound_tightness()
    robustness_study()
    print(f"\ntotal {time.perf_counter() - start:.1f}s")

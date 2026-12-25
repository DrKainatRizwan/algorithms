"""Tour of column generation, branch-and-price, Benders and Lagrangian methods."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from large_scale_decomposition import (benders, branch_and_price, cutting_stock_lp,
                                       dantzig_wolfe, facility_location_instance,
                                       first_fit_decreasing, random_instance,
                                       round_cutting_plan, subgradient)


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def main() -> None:
    rng = np.random.default_rng(0)
    widths = sorted({int(w) for w in rng.integers(80, 400, 30)}, reverse=True)
    demand = [int(d) for d in rng.integers(5, 100, len(widths))]
    print(f"== Cutting stock: {len(widths)} widths, roll 1000 ==")
    print(f"{'smoothing':>9} {'iters':>6} {'LP value':>10} {'seconds':>8}")
    for alpha in (0.0, 0.5, 0.8):
        res, secs = timed(cutting_stock_lp, widths, demand, 1000, smoothing=alpha)
        print(f"{alpha:9.1f} {res.iterations:6d} {res.lp_value:10.3f} {secs:8.2f}")
    plan = round_cutting_plan(res, widths, demand, 1000)
    print(f"integer plan: {len(plan)} rolls (lower bound {int(np.ceil(res.lp_value - 1e-6))})")

    print("\n== Bin packing: branch-and-price on triplet instances, capacity 100 ==")
    print(f"{'items':>5} {'FFD':>4} {'optimal':>7} {'root LP':>8} {'nodes':>6} {'seconds':>8}")
    for triples, seed in ((5, 1), (6, 2), (8, 3)):
        g = np.random.default_rng(seed)
        sizes: list[int] = []
        for _ in range(triples):  # each triple fills one bin exactly
            a = int(g.integers(36, 49))
            b = int(g.integers(26, (100 - a) // 2 + 1))
            sizes += [a, b, 100 - a - b]
        res_bp, secs = timed(branch_and_price, sizes, 100)
        print(f"{len(sizes):5d} {len(first_fit_decreasing(sizes, 100)):4d} "
              f"{len(res_bp.bins):7d} {res_bp.root_bound:8.3f} {res_bp.nodes:6d} {secs:8.2f}")

    prob = facility_location_instance(8, 10, 8, seed=4)
    print("\n== Stochastic facility location: 8 sites, 10 customers, 8 scenarios ==")
    print(f"{'variant':>22} {'iters':>6} {'cuts':>5} {'objective':>10} {'seconds':>8}")
    variants = {"single-cut": dict(multi_cut=False), "multi-cut": {},
                "multi-cut + Pareto": dict(pareto=True),
                "multi-cut + warm LP": dict(warm_start=True)}
    for name, options in variants.items():
        out, secs = timed(benders, prob, **options)
        print(f"{name:>22} {out.iterations:6d} {len(out.cuts):5d} "
              f"{out.objective:10.2f} {secs:8.2f}")
    print("open sites:", np.flatnonzero(out.y).tolist())

    print("\n== Generalised assignment: Lagrangian vs Dantzig-Wolfe ==")
    print(f"{'size':>6} {'LP':>8} {'subgrad':>8} {'DW':>8} {'heuristic':>9} {'gap %':>6}")
    for m, n in ((3, 15), (5, 30), (5, 50)):
        inst = random_instance(m, n, seed=2)
        sg = subgradient(inst)
        dw = dantzig_wolfe(inst)
        gap = 100 * (sg.upper_bound - np.ceil(dw.lower_bound - 1e-6)) / sg.upper_bound
        print(f"{m}x{n:<4} {inst.lp_bound():8.2f} {sg.lower_bound:8.2f} {dw.lower_bound:8.2f} "
              f"{sg.upper_bound:9.0f} {gap:6.2f}")


if __name__ == "__main__":
    main()

"""Compare exact and approximate inference on discrete graphical models."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graphical_inference import (BeliefPropagation, JunctionTree, gibbs_marginals, ising_grid,
                                 partition_function, random_tree, sprinkler_network,
                                 treewidth_upper_bound, variable_elimination)


def max_err(a, b):
    return max(float(np.abs(a[v] - b[v]).max()) for v in a)


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def main() -> None:
    print("== 1. Sprinkler network: P(Rain | WetGrass=1) ==")
    net = sprinkler_network()
    ve = variable_elimination(net, [2], evidence={3: 1})
    jt = JunctionTree(net)
    jt.calibrate(evidence={3: 1})
    print(f"variable elimination: {ve.table[1]:.4f}   junction tree: {jt.marginal([2]).table[1]:.4f}"
          f"   P(evidence)={jt.evidence_probability():.4f}")

    print("\n== 2. Belief propagation on a 40-node random tree (exact) ==")
    tree = random_tree(40, card=3, rng=np.random.default_rng(1))
    bp = BeliefPropagation(tree)
    res = bp.run(200)
    jt = JunctionTree(tree)
    jt.calibrate()
    print(f"converged in {res.iterations} sweeps; max |BP - JT| = "
          f"{max_err(bp.beliefs(), jt.marginals()):.2e}; "
          f"Bethe logZ={bp.log_partition_bethe():.6f} vs exact {jt.log_partition():.6f}")

    print("\n== 3. Loopy BP vs exact on a 5x5 Ising grid, varying coupling ==")
    print(f"{'J':>5} {'BP iters':>9} {'BP err':>10} {'damped err':>11} {'Gibbs err':>10} {'Bethe dlogZ':>12}")
    for J in (0.1, 0.3, 0.5, 0.8, 1.2):
        m = ising_grid(5, 5, J, field=0.3, rng=np.random.default_rng(2))
        jt = JunctionTree(m)
        jt.calibrate()
        exact = jt.marginals()
        bp = BeliefPropagation(m)
        r = bp.run(300, tol=1e-9)
        bpd = BeliefPropagation(m, damping=0.5)
        bpd.run(1500, tol=1e-9)
        gb = gibbs_marginals(m, 1500, rng=np.random.default_rng(0))
        dz = bp.log_partition_bethe() - jt.log_partition()
        tag = "" if r.converged else "*"
        print(f"{J:5.1f} {r.iterations:8d}{tag or ' '} {max_err(bp.beliefs(), exact):10.4f} "
              f"{max_err(bpd.beliefs(), exact):11.4f} {max_err(gb, exact):10.4f} {dz:12.4f}")
    print("(* = undamped BP did not converge within 300 sweeps)")

    print("\n== 4. Exact inference cost on n x n grids (width = greedy min-fill bound; treewidth is n) ==")
    print(f"{'grid':>5} {'width':>6} {'max clique':>11} {'table entries':>14} {'JT time (s)':>12}")
    for n in (4, 6, 8, 10):
        m = ising_grid(n, n, 0.5, rng=np.random.default_rng(3))
        (jt, _), dt = timed(lambda: (lambda j: (j, j.calibrate()))(JunctionTree(m)))
        print(f"{n:>3}x{n:<2} {treewidth_upper_bound(m):6d} {jt.max_clique_size:11d} "
              f"{jt.total_table_size:14d} {dt:12.3f}")

    print("\n== 5. Cross-check: log Z by elimination vs junction tree (6x6 grid) ==")
    m = ising_grid(6, 6, 0.7, rng=np.random.default_rng(4))
    jt = JunctionTree(m)
    jt.calibrate()
    print(f"VE logZ = {np.log(partition_function(m)):.6f}   JT logZ = {jt.log_partition():.6f}")

    print("\n== 6. MAP on a 4x4 grid: max-product BP vs exact junction tree ==")
    m = ising_grid(4, 4, 0.8, field=0.5, rng=np.random.default_rng(5))
    jt = JunctionTree(m)
    jt.calibrate(mode="max")
    exact_a, val = jt.map_assignment()
    bp = BeliefPropagation(m, mode="max", damping=0.3)
    bp.run(500)
    approx = bp.map_assignment()
    print(f"exact MAP log-score {np.log(val):.4f}; loopy max-product log-score "
          f"{np.log(m.score(approx)):.4f}; hamming distance "
          f"{sum(exact_a[v] != approx[v] for v in exact_a)}")


if __name__ == "__main__":
    main()

"""Tour of the parameterised toolkit on synthetic instances."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from param_algorithms import colour_coding, compression, decomposition, kernels, treewidth_dp
from param_algorithms.graph import gnp, grid, partial_k_tree, planted_cover


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def main() -> None:
    rng = np.random.default_rng(2024)

    print("== Vertex cover: kernel + search tree ==")
    for n, k, m in [(500, 15, 1200), (4000, 40, 9000)]:
        g = planted_cover(n, k, m, rng)
        kernel = kernels.kernelise(g, k)
        cover, secs = timed(kernels.vertex_cover, g, k)
        print(f"planted n={n:4d} m={m:4d} k={k} | kernel n={len(kernel.graph)} "
              f"forced={len(kernel.forced)} | cover={len(cover)} ({secs:.2f}s)")

    # A hard random core surrounded by 1500 pendant vertices on 20 hubs.
    g = gnp(100, 0.08, rng)
    for leaf in range(100, 1600):
        g.add_edge(leaf, leaf % 20)
    opt = len(kernels.minimum_vertex_cover(g))
    kernel = kernels.kernelise(g, opt)
    rest, heads = kernels.crown_reduction(g)
    print(f"core+periphery: n={len(g)} optimum={opt} | kernel n={len(kernel.graph)} "
          f"| crown rule leaves n={len(rest)} (heads={len(heads)})")
    for use_kernel in (False, True):
        stats = kernels.SearchStats()
        _, secs = timed(kernels.vertex_cover, g, opt - 1, use_kernel=use_kernel, stats=stats)
        print(f"  refute k={opt - 1}, kernel={use_kernel!s:5}: "
              f"nodes={stats.nodes:5d} {secs:.2f}s")

    print("\n== Colour coding ==")
    g = gnp(120, 0.035, rng)
    for k in (5, 7, 9):
        path, secs = timed(colour_coding.find_k_path, g, k, rng)
        print(f"k={k}: trials<={colour_coding.trials_needed(k, 0.01):5d} "
              f"found={path is not None} {secs:.2f}s")
    (mean, err), secs = timed(colour_coding.count_paths_estimate, g, 5, 200, rng)
    print(f"estimated 5-vertex paths: {mean:.0f} +/- {err:.0f} ({secs:.2f}s)")

    print("\n== Iterative compression ==")
    g = gnp(45, 0.07, rng)
    for name, solver in [("odd cycle transversal", compression.odd_cycle_transversal),
                         ("feedback vertex set", compression.feedback_vertex_set)]:
        start = time.perf_counter()
        k = 0
        while (solution := solver(g, k)) is None:
            k += 1
        print(f"{name:22s}: optimum {len(solution)} ({time.perf_counter() - start:.2f}s)")

    print("\n== Treewidth dynamic programming ==")
    instances = [("partial 3-tree n=600", partial_k_tree(600, 3, 0.8, rng), 4),
                 ("partial 6-tree n=200", partial_k_tree(200, 6, 0.8, rng), None),
                 ("grid 6x40", grid(6, 40), 3)]
    for name, g, q in instances:
        td = decomposition.make_nice(g)
        (mis, _), t1 = timed(treewidth_dp.max_weight_independent_set, g, decomposition=td)
        (dom, _), t2 = timed(treewidth_dp.min_weight_dominating_set, g, decomposition=td)
        line = (f"{name:21s} width={td.width} | MIS={mis:3d} ({t1:.2f}s) "
                f"domset={dom:3d} ({t2:.2f}s)")
        if q is not None:
            cols, t3 = timed(treewidth_dp.count_colourings, g, q, td)
            line += f" {q}-colourings: {len(str(cols))} digits ({t3:.2f}s)"
        print(line)

    print("\n== Heuristic versus exact treewidth ==")
    for trial in range(4):
        g = gnp(13, 0.3, rng)
        exact, _ = decomposition.exact_treewidth(g)
        widths = [decomposition.make_nice(g, decomposition.heuristic_order(g, s)).width
                  for s in ("min_degree", "min_fill")]
        print(f"graph {trial}: exact={exact} min_degree={widths[0]} min_fill={widths[1]}")


if __name__ == "__main__":
    main()

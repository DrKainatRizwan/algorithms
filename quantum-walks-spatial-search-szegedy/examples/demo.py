"""Tour of quantum-walk spreading, spatial search and hitting times."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantum_walk_search import (CoinedWalk, LineWalk, SpatialSearch, complete_graph,  # noqa: E402
                                 cycle_graph, decoherent_cycle_walk, fit_power_law,
                                 hypercube_critical_gamma, hypercube_graph,
                                 laplacian_critical_gamma, mean_hitting_time, restart_cost,
                                 torus_graph, transition_matrix)
from quantum_walk_search.szegedy import quantum_hitting_time  # noqa: E402


def main() -> None:
    begin = time.perf_counter()
    print("1. Spread on the line (standard deviation of position)")
    print(f"{'steps':>7}{'quantum':>10}{'classical':>11}")
    for t in (25, 100, 400):
        print(f"{t:>7}{LineWalk(t).step(t).std():>10.2f}{np.sqrt(t):>11.2f}")

    print("\n2. Coined search on the hypercube")
    print(f"{'N':>6}{'steps':>7}{'success':>9}")
    sizes, times = [], []
    for d in (6, 8, 10, 12):
        t, p = CoinedWalk(hypercube_graph(d), [5]).first_peak(200)
        sizes.append(2**d)
        times.append(t)
        print(f"{2**d:>6}{t:>7}{p:>9.3f}")
    print(f"fitted steps ~ N^{fit_power_law(sizes, times)[0]:.3f}")

    print("\n3. Coined search on the 2D torus (measure and restart)")
    print(f"{'N':>6}{'steps':>7}{'cost':>8}{'classical':>11}")
    sizes, costs, classical = [], [], []
    for side in (8, 16, 32):
        g = torus_graph((side, side))
        curve = CoinedWalk(g, [0]).success_curve(4 * side)
        t, cost = restart_cost(curve)
        h = mean_hitting_time(transition_matrix(g), [0])
        sizes.append(g.n)
        costs.append(cost)
        classical.append(h)
        print(f"{g.n:>6}{t:>7}{cost:>8.1f}{h:>11.1f}")
    print(f"exponents: quantum {fit_power_law(sizes, costs)[0]:.3f}, "
          f"classical {fit_power_law(sizes, classical)[0]:.3f}")

    print("\n4. Continuous-time search (best success probability)")
    graphs = {
        "complete K_256": (complete_graph(256), 1 / 256),
        "hypercube d=8": (hypercube_graph(8), hypercube_critical_gamma(8)),
    }
    for name, shape in (("torus 16x16", (16, 16)), ("torus 4^5", (4,) * 5)):
        g = torus_graph(shape)
        graphs[name] = (g, laplacian_critical_gamma(g))
    for name, (g, gamma) in graphs.items():
        grid = np.linspace(0, 4 * np.sqrt(g.n), 161)
        curve = SpatialSearch(g, 0, gamma).success_curve(grid)
        best = int(np.argmax(curve))
        print(f"  {name:<16} N={g.n:<5} gamma={gamma:.4f}  p={curve[best]:.3f} "
              f"at t={grid[best]:.1f}")

    print("\n5. Szegedy hitting time on cycles")
    print(f"{'N':>6}{'quantum':>9}{'classical':>11}")
    sizes, quantum, classical = [], [], []
    for n in (16, 32, 64, 128):
        p = transition_matrix(cycle_graph(n))
        sizes.append(n)
        quantum.append(quantum_hitting_time(p, [0]))
        classical.append(mean_hitting_time(p, [0]))
        print(f"{n:>6}{quantum[-1]:>9}{classical[-1]:>11.1f}")
    print(f"exponents: quantum {fit_power_law(sizes, quantum)[0]:.3f}, "
          f"classical {fit_power_law(sizes, classical)[0]:.3f}")

    print("\n6. Decoherence on C_101 after 40 steps")
    x = np.arange(101)
    signed = np.where(x > 50, x - 101, x)
    for p in (0.0, 0.05, 0.2, 1.0):
        dist = decoherent_cycle_walk(101, 40, p)
        print(f"  p={p:<5} std={np.sqrt(dist @ signed**2 - (dist @ signed) ** 2):.2f}")
    print(f"\nTotal time: {time.perf_counter() - begin:.1f} s")


if __name__ == "__main__":
    main()

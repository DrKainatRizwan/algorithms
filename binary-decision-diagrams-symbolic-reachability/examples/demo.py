"""Tour of the decision-diagram toolkit."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from decision_diagrams import (  # noqa: E402
    BDD,
    achilles_function,
    adder_outputs,
    dining_philosophers,
    grid_graph,
    network_reliability,
    peterson,
    queens,
    sift,
    simple_paths,
)


def main() -> None:
    print("== N-queens ==")
    for n in (4, 5, 6, 7, 8):
        t = time.perf_counter()
        bdd, f = queens(n)
        print(f"n={n}: {bdd.count(f):3d} solutions, {bdd.size(f):5d} nodes, "
              f"{time.perf_counter() - t:.2f}s")

    print("\n== Sifting on x0*xk + x1*x(k+1) + ... ==")
    for pairs in (6, 9, 12):
        bdd = BDD(2 * pairs)
        f = achilles_function(bdd, pairs)
        before = bdd.size(f)
        t = time.perf_counter()
        after = sift(bdd, [f])
        print(f"k={pairs:2d}: {before:5d} -> {after:3d} nodes, {time.perf_counter() - t:.2f}s")

    print("\n== Adder equivalence (16-bit, interleaved order) ==")
    bdd = BDD(32)
    a, b = list(range(0, 32, 2)), list(range(1, 32, 2))
    ripple = adder_outputs(bdd, a, b, "ripple")
    print("ripple == lookahead:", ripple == adder_outputs(bdd, a, b, "lookahead"))
    broken = adder_outputs(bdd, a, b, "ripple", faulty_bit=9)
    miter = bdd.or_(*[bdd.xor(p, q) for p, q in zip(ripple, broken)])
    w = bdd.pick(miter, range(32))
    x = sum(w[v] << i for i, v in enumerate(a))
    y = sum(w[v] << i for i, v in enumerate(b))
    got = sum(bdd.evaluate(f, w) << i for i, f in enumerate(broken))
    print(f"fault at bit 9 exposed by {x} + {y}: faulty circuit gives {got}, not {x + y}")

    print("\n== Simple corner-to-corner paths in a grid (ZDD) ==")
    for side in (4, 5, 6, 7, 8):
        t = time.perf_counter()
        z, root = simple_paths(grid_graph(side), (0, 0), (side - 1, side - 1))
        print(f"{side}x{side}: {z.count(root):>15,d} paths, {z.size(root):6d} nodes, "
              f"{time.perf_counter() - t:.2f}s")

    print("\n== Network reliability (4x4 grid, edge up w.p. 0.9) ==")
    edges = grid_graph(4)
    print(f"P(corners connected) = {network_reliability(edges, [0.9] * len(edges), (0, 0), (3, 3)):.6f}")

    print("\n== Model checking ==")
    for n in (4, 8, 12):
        t = time.perf_counter()
        system = dining_philosophers(n)
        result = system.reachable()
        print(f"philosophers n={n:2d}: {result.states:7,d} reachable states, "
              f"depth {result.depth:2d}, {time.perf_counter() - t:.2f}s")
    system = dining_philosophers(4)
    print("deadlock trace:", system.counterexample(system.deadlocks()))
    for faulty in (False, True):
        s = peterson(faulty)
        trace = s.counterexample(s.bdd.and_(s.equals(0, 3), s.equals(1, 3)))
        label = "faulty Peterson" if faulty else "Peterson"
        print(f"{label}: {'mutual exclusion holds' if trace is None else trace}")


if __name__ == "__main__":
    main()

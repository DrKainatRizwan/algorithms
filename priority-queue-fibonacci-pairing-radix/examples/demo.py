"""Benchmark the heaps on Dijkstra workloads and raw push/pop streams."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from heap_zoo import (BinaryHeap, DAryHeap, FibonacciHeap, PairingHeap, RadixHeap,
                      decrease_key_stress_graph, dijkstra, dijkstra_heapq,
                      dijkstra_lazy, grid_graph, random_graph)

DK = [("binary", BinaryHeap), ("4-ary", lambda: DAryHeap(4)),
      ("pairing", PairingHeap), ("fibonacci", FibonacciHeap)]


def run(label, graph, src=0):
    ref = dijkstra_heapq(graph, src)
    print(f"\n{label}: n={len(graph)}, m={sum(map(len, graph))}")
    print(f"  {'variant':<22}{'time(ms)':>9}{'compares':>10}{'pushes':>9}{'dec-keys':>10}")
    for name, mk in DK:
        t = time.perf_counter()
        r = dijkstra(graph, src, mk)
        ms = (time.perf_counter() - t) * 1000
        assert r.dist == ref
        print(f"  {name + ' (dec-key)':<22}{ms:>9.1f}{r.stats.comparisons:>10}{r.stats.pushes:>9}{r.stats.decrease_keys:>10}")
    for name, mk in DK + [("radix", RadixHeap)]:
        t = time.perf_counter()
        r = dijkstra_lazy(graph, src, mk)
        ms = (time.perf_counter() - t) * 1000
        assert r.dist == ref
        print(f"  {name + ' (lazy)':<22}{ms:>9.1f}{r.stats.comparisons:>10}{r.stats.pushes:>9}{0:>10}")


def main():
    run("Sparse random graph", random_graph(4000, 20000, max_w=1000, seed=1))
    run("Grid 60x60", grid_graph(60, 60, seed=2))
    run("Decrease-key stress DAG", decrease_key_stress_graph(220, seed=3))

    print("\nRaw stream: 20000 pushes then drain")
    rng = random.Random(0)
    keys = [rng.randrange(10**6) for _ in range(20000)]
    for name, mk in DK + [("radix", RadixHeap)]:
        h = mk()
        t = time.perf_counter()
        for k in keys:
            h.push(k)
        out = [k for k, _ in h.drain()]
        ms = (time.perf_counter() - t) * 1000
        assert out == sorted(keys)
        print(f"  {name:<10}{ms:>8.1f} ms  {h.stats.comparisons:>9} comparisons")


if __name__ == "__main__":
    main()

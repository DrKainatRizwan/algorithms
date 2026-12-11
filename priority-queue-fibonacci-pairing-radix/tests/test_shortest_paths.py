import math

import pytest

from heap_zoo import (BinaryHeap, DAryHeap, FibonacciHeap, PairingHeap, RadixHeap,
                      bellman_ford, decrease_key_stress_graph, dijkstra,
                      dijkstra_heapq, dijkstra_lazy, grid_graph, heap_sort,
                      merge_sorted_runs, prim_mst, random_graph)

DK = [BinaryHeap, lambda: DAryHeap(4), PairingHeap, FibonacciHeap]


@pytest.mark.parametrize("mk", DK)
def test_dijkstra_matches_bellman_ford(mk):
    g = random_graph(150, 600, seed=2)
    src = 0
    assert dijkstra(g, src, mk).dist == bellman_ford(g, src)


@pytest.mark.parametrize("mk", DK + [RadixHeap])
def test_lazy_dijkstra_matches_reference(mk):
    g = random_graph(300, 1500, max_w=1000, seed=4, directed=False)
    assert dijkstra_lazy(g, 5, mk).dist == dijkstra_heapq(g, 5)


def test_grid_graph_all_variants_agree():
    g = grid_graph(15, 15, seed=1)
    ref = dijkstra_heapq(g, 0)
    for mk in DK:
        assert dijkstra(g, 0, mk).dist == ref
    assert dijkstra_lazy(g, 0, RadixHeap).dist == ref


def test_path_reconstruction_sums_to_distance():
    g = random_graph(80, 300, seed=9)
    res = dijkstra(g, 0, FibonacciHeap)
    t = max((i for i, d in enumerate(res.dist) if d < math.inf), key=lambda i: res.dist[i])
    path = res.path_to(t)
    assert path[0] == 0 and path[-1] == t
    total = sum(min(w for v, w in g[a] if v == b) for a, b in zip(path, path[1:]))
    assert total == res.dist[t]


def test_unreachable_vertices_are_inf():
    g = [[(1, 3)], [], [(0, 1)]]
    res = dijkstra(g, 0, BinaryHeap)
    assert res.dist == [0, 3, math.inf]
    assert res.path_to(2) == []


def test_stress_graph_triggers_decrease_keys():
    g = decrease_key_stress_graph(40, seed=1)
    res = dijkstra(g, 0, PairingHeap)
    assert res.stats.decrease_keys > 40 * 39 // 4
    assert res.dist == bellman_ford(g, 0)
    # decrease-key variant never holds more than n entries; lazy one pushes more
    lazy = dijkstra_lazy(g, 0, BinaryHeap)
    assert lazy.stats.pushes > res.stats.pushes


def test_negative_weight_rejected():
    with pytest.raises(ValueError):
        dijkstra([[(1, -1)], []], 0, BinaryHeap)


@pytest.mark.parametrize("mk", DK)
def test_prim_total_weight_agrees(mk):
    g = random_graph(120, 500, max_w=50, seed=6, directed=False)
    base, _ = prim_mst(g, BinaryHeap)
    total, edges = prim_mst(g, mk)
    assert total == base and len(edges) == 119


def test_prim_known_example():
    g = [[] for _ in range(4)]
    for u, v, w in [(0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 3, 10), (0, 2, 5)]:
        g[u].append((v, w))
        g[v].append((u, w))
    assert prim_mst(g, FibonacciHeap)[0] == 6


@pytest.mark.parametrize("mk", DK + [RadixHeap])
def test_heap_sort_and_merge(mk):
    import random
    rng = random.Random(0)
    xs = [rng.randrange(1000) for _ in range(300)]
    assert heap_sort(xs, mk) == sorted(xs)
    runs = [sorted(rng.randrange(1000) for _ in range(rng.randrange(0, 40))) for _ in range(9)]
    if mk is RadixHeap:
        runs = [r for r in runs]  # still monotone: merge only pushes >= last popped
    assert merge_sorted_runs(runs, mk) == sorted(x for r in runs for x in r)


def test_generators_deterministic_and_sized():
    a, b = random_graph(50, 200, seed=3), random_graph(50, 200, seed=3)
    assert a == b
    assert sum(len(x) for x in a) == 200
    assert sum(len(x) for x in grid_graph(4, 5)) == 2 * (3 * 5 + 4 * 4)

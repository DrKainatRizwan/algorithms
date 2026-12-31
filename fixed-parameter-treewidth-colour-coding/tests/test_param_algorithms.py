"""Every exact routine is cross-checked against exhaustive search."""

from itertools import combinations, permutations, product

import numpy as np
import pytest

from param_algorithms import (Graph, colour_coding, compression, decomposition,
                              kernels, treewidth_dp)
from param_algorithms.graph import gnp, grid, partial_k_tree, planted_cover


def small_graphs(count=25, n=9, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield gnp(n, float(rng.uniform(0.1, 0.6)), rng)


def smallest(g, predicate):
    for size in range(len(g) + 1):
        if any(predicate(set(c)) for c in combinations(g.vertices, size)):
            return size
    raise AssertionError("no solution")


def cover_number(g):
    return smallest(g, g.is_vertex_cover)


def brute_paths(g, k):
    return [p for p in permutations(g.vertices, k)
            if p[0] < p[-1] and all(b in g.adj[a] for a, b in zip(p, p[1:]))]


def test_bipartite_matching_is_maximum_and_konig_tight():
    rng = np.random.default_rng(1)
    for _ in range(30):
        adj = {u: {int(v) for v in np.nonzero(rng.random(6) < 0.3)[0]} for u in range(6)}
        match = kernels.bipartite_matching(adj)
        assert len(set(match.values())) == len(match)
        assert all(v in adj[u] for u, v in match.items())
        left, right = kernels.konig_cover(adj, match)
        assert len(left) + len(right) == len(match)
        assert all(u in left or v in right for u in adj for v in adj[u])


def test_lp_reduction_is_persistent():
    for g in small_graphs(seed=2):
        ones, zeros, halves = kernels.lp_reduction(g)
        assert ones | zeros | halves == set(g.adj)
        assert len(ones) + cover_number(g.subgraph(halves)) == cover_number(g)
        assert len(halves) <= 2 * cover_number(g)


def test_crown_reduction_preserves_optimum():
    removed = 0
    for g in small_graphs(seed=3):
        rest, taken = kernels.crown_reduction(g)
        removed += len(taken)
        assert len(taken) + cover_number(rest) == cover_number(g)
    assert removed > 0


def test_kernel_size_bound():
    rng = np.random.default_rng(4)
    g = planted_cover(500, 12, 900, rng)
    kernel = kernels.kernelise(g, 12)
    assert kernel.feasible
    assert len(kernel.graph) <= 2 * kernel.k


@pytest.mark.parametrize("use_kernel", [True, False])
def test_vertex_cover_decision_is_exact(use_kernel):
    for g in small_graphs(n=10, seed=5):
        opt = cover_number(g)
        found = kernels.vertex_cover(g, opt, use_kernel=use_kernel)
        assert found is not None and len(found) <= opt and g.is_vertex_cover(found)
        assert kernels.vertex_cover(g, opt - 1, use_kernel=use_kernel) is None


def test_minimum_vertex_cover_on_cycles():
    for n in (3, 4, 7, 10):
        cycle = Graph(edges=[(i, (i + 1) % n) for i in range(n)])
        assert len(kernels.minimum_vertex_cover(cycle)) == (n + 1) // 2


def test_k_path_matches_exhaustive_search():
    rng = np.random.default_rng(6)
    for g in small_graphs(count=12, n=8, seed=7):
        path = colour_coding.find_k_path(g, 5, rng, failure=1e-4)
        assert (path is not None) == bool(brute_paths(g, 5))
        if path:
            assert len(set(path)) == 5
            assert all(b in g.adj[a] for a, b in zip(path, path[1:]))


def test_min_weight_path_is_optimal():
    rng = np.random.default_rng(8)
    g = gnp(8, 0.6, rng)
    w = {e: float(rng.integers(1, 20)) for e in g.edges()}
    value, path = colour_coding.min_weight_k_path(g, 4, rng, w, failure=1e-6)

    def cost(p):
        return sum(w[tuple(sorted(e))] for e in zip(p, p[1:]))

    assert value == cost(path) == min(map(cost, brute_paths(g, 4)))


def test_path_count_estimator_is_unbiased():
    rng = np.random.default_rng(9)
    g = gnp(10, 0.5, rng)
    mean, error = colour_coding.count_paths_estimate(g, 4, 600, rng)
    assert abs(mean - len(brute_paths(g, 4))) < 4 * error


def test_trial_count_guarantees_failure_bound():
    for k in (2, 5, 8):
        trials = colour_coding.trials_needed(k, 0.05)
        assert (1 - colour_coding.success_probability(k)) ** trials <= 0.05


def test_odd_cycle_transversal_is_exact():
    for g in small_graphs(seed=10):
        opt = smallest(g, lambda s: g.without(s).two_colouring() is not None)
        found = compression.odd_cycle_transversal(g, opt)
        assert found is not None and len(found) <= opt
        assert g.without(found).two_colouring() is not None
        assert compression.odd_cycle_transversal(g, opt - 1) is None


def test_feedback_vertex_set_is_exact():
    for g in small_graphs(count=40, seed=11):
        opt = smallest(g, lambda s: g.without(s).is_forest())
        found = compression.feedback_vertex_set(g, opt)
        assert found is not None and len(found) <= opt
        assert g.without(found).is_forest()
        assert compression.feedback_vertex_set(g, opt - 1) is None


def test_exact_treewidth_of_known_families():
    path = Graph(edges=[(i, i + 1) for i in range(7)])
    clique = Graph(edges=combinations(range(6), 2))
    assert decomposition.exact_treewidth(path)[0] == 1
    assert decomposition.exact_treewidth(clique)[0] == 5
    assert decomposition.exact_treewidth(grid(3, 5))[0] == 3


def test_nice_decomposition_is_valid():
    g = partial_k_tree(40, 3, 0.8, np.random.default_rng(12))
    td = decomposition.make_nice(g)
    nodes = td.nodes
    assert nodes[-1].bag == ()
    for node in nodes:
        kids = [set(nodes[c].bag) for c in node.children]
        if node.kind == "join":
            assert kids == [set(node.bag)] * 2
        elif node.kind == "introduce":
            assert kids[0] | {node.vertex} == set(node.bag) and node.vertex not in kids[0]
        elif node.kind == "forget":
            assert kids[0] - {node.vertex} == set(node.bag) and node.vertex in kids[0]
    for u, v in g.edges():
        assert any(u in n.bag and v in n.bag for n in nodes)
    # Connectivity: each vertex is forgotten exactly once.
    forgotten = [n.vertex for n in nodes if n.kind == "forget"]
    assert sorted(forgotten) == g.vertices


def test_independent_set_matches_brute_force():
    rng = np.random.default_rng(13)
    for g in small_graphs(seed=14):
        w = {v: int(rng.integers(1, 10)) for v in g.vertices}
        value, chosen = treewidth_dp.max_weight_independent_set(g, w)
        best = max(sum(w[v] for v in s)
                   for r in range(len(g) + 1) for s in combinations(g.vertices, r)
                   if g.subgraph(s).num_edges() == 0)
        assert value == best == sum(w[v] for v in chosen)
        assert g.subgraph(chosen).num_edges() == 0


def test_dominating_set_matches_brute_force():
    rng = np.random.default_rng(15)
    for g in small_graphs(seed=16):
        w = {v: int(rng.integers(1, 10)) for v in g.vertices}

        def dominates(s):
            return all(v in s or g.adj[v] & s for v in g.adj)

        best = min(sum(w[v] for v in s)
                   for r in range(len(g) + 1) for s in combinations(g.vertices, r)
                   if dominates(set(s)))
        value, chosen = treewidth_dp.min_weight_dominating_set(g, w)
        assert dominates(chosen)
        assert value == best == sum(w[v] for v in chosen)


def test_colouring_counts():
    for g in small_graphs(count=12, n=7, seed=17):
        brute = sum(all(c[u] != c[v] for u, v in g.edges())
                    for c in product(range(3), repeat=len(g)))
        assert treewidth_dp.count_colourings(g, 3) == brute
    tree = Graph(edges=[(i, (i - 1) // 2) for i in range(1, 60)])
    assert treewidth_dp.count_colourings(tree, 3) == 3 * 2**59


def test_invalid_arguments():
    with pytest.raises(ValueError):
        Graph(edges=[(1, 1)])
    with pytest.raises(ValueError):
        decomposition.make_nice(Graph([0, 1]), [0])
    with pytest.raises(ValueError):
        colour_coding.trials_needed(3, 0.0)

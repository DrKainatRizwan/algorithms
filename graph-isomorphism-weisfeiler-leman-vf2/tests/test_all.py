import math
import pytest

from graph_isomorphism import *


def test_relabel_and_is_isomorphism():
    g = petersen_graph()
    p = random_permutation(10, 1)
    h = g.relabel(p)
    assert g.is_isomorphism(h, p)
    assert not g.is_isomorphism(h, list(range(10))) or g == h


def test_wl1_fails_on_regular_pair():
    a = cycle_graph(6)
    b = disjoint_union(cycle_graph(3), cycle_graph(3))
    assert wl1_equivalent(a, b)
    assert not wl2_equivalent(a, b)


def test_wl1_distinguishes_path_and_star_like():
    assert not wl1_equivalent(path_graph(5), cycle_graph(5))


def test_wl2_fails_on_srg_pair():
    r, s = rook_graph_4x4(), shrikhande_graph()
    assert r.degree_sequence() == s.degree_sequence()
    assert wl2_equivalent(r, s)


def test_canonical_separates_srg_pair():
    assert not are_isomorphic(rook_graph_4x4(), shrikhande_graph())
    assert find_isomorphism(rook_graph_4x4(), shrikhande_graph()) is None


def test_wl_invariant_under_relabel():
    g = random_gnp(15, 0.3, 4)
    h = g.relabel(random_permutation(15, 5))
    assert wl1_equivalent(g, h) and wl2_equivalent(g, h)


def test_vf2_finds_valid_isomorphism():
    g = random_regular(14, 3, 2)
    h = g.relabel(random_permutation(14, 9))
    m = find_isomorphism(g, h)
    assert m is not None and g.is_isomorphism(h, m)


@pytest.mark.parametrize("g,size", [
    (petersen_graph(), 120), (complete_graph(5), 120), (cycle_graph(6), 12),
    (hypercube_graph(3), 48), (path_graph(5), 2), (empty_graph(4), 24),
])
def test_automorphism_counts_vf2_and_canonical(g, size):
    assert count_isomorphisms(g, g) == size
    assert automorphism_group_size(g) == size


def test_srg_automorphisms():
    assert automorphism_group_size(shrikhande_graph()) == 192
    assert automorphism_group_size(rook_graph_4x4()) == 1152


def test_generators_are_automorphisms():
    g = petersen_graph()
    res = canonical_form(g)
    assert res.generators
    for a in res.generators:
        assert g.is_isomorphism(g, a)


def test_canonical_form_invariant_and_labeling():
    g = random_gnp(18, 0.35, 11)
    for s in range(4):
        p = random_permutation(18, s)
        h = g.relabel(p)
        cg, ch = canonical_form(g), canonical_form(h)
        assert cg.graph == ch.graph
        assert g.relabel(cg.labeling) == cg.graph


def test_non_isomorphic_random_regular():
    a, b = random_regular(12, 3, 1), random_regular(12, 3, 2)
    assert are_isomorphic(a, b) == (find_isomorphism(a, b) is not None)


def test_induced_subgraph():
    t = petersen_graph()
    assert find_induced_subgraph(t, cycle_graph(5)) is not None
    assert find_induced_subgraph(t, cycle_graph(3)) is None  # girth 5
    m = find_induced_subgraph(t, path_graph(4))
    assert m and all(t.has_edge(m[i], m[i + 1]) for i in range(3)) and not t.has_edge(m[0], m[3])


def test_complement_and_edge_cases():
    g = path_graph(4)
    assert complement(complement(g)) == g
    assert canonical_form(Graph(0)).aut_size == 1
    assert automorphism_group_size(Graph(1)) == 1
    with pytest.raises(ValueError):
        Graph(2, [(0, 0)])


def test_orbit_pruning_keeps_leaves_small():
    res = canonical_form(complete_graph(8))
    assert res.aut_size == math.factorial(8)
    assert res.leaves < 200

import numpy as np
import pytest

from graphical_inference import (BeliefPropagation, Factor, JunctionTree, chain,
                                 elimination_order, exact_marginals_on_tree, gibbs_marginals,
                                 is_tree, ising_grid, map_elimination, partition_function,
                                 random_factor_model, random_tree, sprinkler_network,
                                 treewidth_upper_bound, variable_elimination)
from graphical_inference.junction_tree import (build_cliques, max_weight_spanning_tree,
                                               running_intersection_holds)


def max_err(m1, m2):
    return max(float(np.abs(m1[v] - m2[v]).max()) for v in m1)


# ---------------- factors ----------------
def test_factor_product_and_marginalize_match_einsum():
    rng = np.random.default_rng(1)
    a, b = rng.random((2, 3)), rng.random((3, 4))
    f = Factor([0, 1], a).product(Factor([1, 2], b))
    assert f.vars == (0, 1, 2)
    assert np.allclose(f.table, np.einsum("ij,jk->ijk", a, b))
    assert np.allclose(f.marginalize([1]).table, a @ b)


def test_factor_product_handles_permuted_scope():
    rng = np.random.default_rng(2)
    a, b = rng.random((2, 3)), rng.random((3, 2))
    f = Factor([0, 1], a).product(Factor([1, 0], b))
    assert np.allclose(f.table, a * b.T)


def test_factor_reduce_and_divide():
    t = np.arange(1.0, 7.0).reshape(2, 3)
    f = Factor([5, 7], t)
    assert np.allclose(f.reduce({7: 2}).table, t[:, 2])
    g = f.product(Factor([7], np.array([1.0, 2.0, 4.0])))
    assert np.allclose(g.divide(Factor([7], np.array([1.0, 2.0, 4.0]))).table, t)


def test_cardinality_mismatch_rejected():
    with pytest.raises(ValueError):
        Factor([0], np.ones(2)).product(Factor([0], np.ones(3)))


# ---------------- elimination ----------------
def test_variable_elimination_matches_brute_force():
    m = random_factor_model(8, 9, rng=np.random.default_rng(3))
    got = variable_elimination(m, [2, 5])
    want = m.brute_marginal([2, 5])
    assert got.vars == want.vars or set(got.vars) == set(want.vars)
    g = got.table if got.vars == want.vars else got.table.T
    assert np.allclose(g, want.table)


def test_partition_function_matches_brute_force():
    m = random_factor_model(9, 10, rng=np.random.default_rng(4))
    assert partition_function(m) == pytest.approx(m.brute_partition())


def test_sprinkler_posterior_with_evidence():
    m = sprinkler_network()
    post = variable_elimination(m, [2], evidence={3: 1})   # P(Rain | WetGrass)
    assert post.table[1] == pytest.approx(0.7079, abs=1e-3)
    assert np.allclose(post.table, m.brute_marginal([2], {3: 1}).table)


def test_map_elimination_matches_brute_force():
    m = random_factor_model(8, 10, rng=np.random.default_rng(5))
    a, val = map_elimination(m)
    b, bval = m.brute_map()
    assert val == pytest.approx(bval)
    assert m.score(a) == pytest.approx(bval)


def test_elimination_width_of_grid_and_tree():
    g = ising_grid(4, 4, 0.3)
    assert treewidth_upper_bound(g) in (4, 5)          # true treewidth is 4
    assert treewidth_upper_bound(random_tree(15)) == 1
    order, _ = elimination_order(g.neighbours(), "min_degree")
    assert sorted(order) == list(range(16))


# ---------------- belief propagation ----------------
def test_bp_exact_on_tree():
    m = random_tree(12, card=3, rng=np.random.default_rng(6))
    assert is_tree(m)
    bp = exact_marginals_on_tree(m)
    exact = {v: m.brute_marginal([v]).table for v in m.variables}
    assert max_err(bp, exact) < 1e-10


def test_bethe_logz_exact_on_tree_and_evidence():
    m = random_tree(9, card=2, rng=np.random.default_rng(7))
    bp = BeliefPropagation(m)
    assert bp.run(100).converged
    assert bp.log_partition_bethe() == pytest.approx(np.log(m.brute_partition()), abs=1e-9)
    bp = BeliefPropagation(m, evidence={3: 1})
    bp.run(100)
    want = m.brute_marginal([0], {3: 1}).table
    assert np.allclose(bp.belief(0), want)


def test_loopy_bp_not_tree_and_close_for_weak_coupling():
    m = ising_grid(4, 4, 0.2, rng=np.random.default_rng(8))
    assert not is_tree(m)
    bp = BeliefPropagation(m)
    assert bp.run(500).converged
    exact = {v: m.brute_marginal([v]).table for v in m.variables}
    assert max_err(bp.beliefs(), exact) < 5e-3


def test_max_product_map_on_tree():
    m = random_tree(10, card=3, rng=np.random.default_rng(9))
    bp = BeliefPropagation(m, mode="max")
    bp.run(100)
    a = bp.map_assignment()
    _, best = m.brute_map()
    assert m.score(a) == pytest.approx(best)


def test_damping_reaches_fixed_point_on_stronger_coupling():
    m = ising_grid(4, 4, 0.6, rng=np.random.default_rng(10))
    bp = BeliefPropagation(m, damping=0.5)
    r = bp.run(2000, tol=1e-9)
    assert r.converged
    for b in bp.beliefs().values():
        assert b.sum() == pytest.approx(1.0)


# ---------------- junction tree ----------------
def test_junction_tree_marginals_exact_on_loopy_model():
    m = ising_grid(4, 4, 1.0, rng=np.random.default_rng(11))
    jt = JunctionTree(m)
    jt.calibrate()
    exact = {v: m.brute_marginal([v]).table for v in m.variables}
    assert max_err(jt.marginals(), exact) < 1e-10
    assert jt.log_partition() == pytest.approx(np.log(m.brute_partition()))
    assert jt.calibration_error() < 1e-10


def test_junction_tree_structure_running_intersection():
    m = random_factor_model(12, 14, rng=np.random.default_rng(12))
    jt = JunctionTree(m)
    assert running_intersection_holds(jt.cliques, jt.edges)
    assert len(jt.edges) == len(jt.cliques) - 1
    for f in m.factors:
        assert any(set(f.vars) <= c for c in jt.cliques)


def test_bad_spanning_tree_violates_running_intersection():
    cl = [frozenset({0, 1}), frozenset({1, 2}), frozenset({2, 3}), frozenset({3, 0, 4})]
    assert not running_intersection_holds(cl, [(0, 1), (1, 2), (2, 3)])
    good = [frozenset({0, 1}), frozenset({1, 2}), frozenset({2, 3})]
    assert running_intersection_holds(good, max_weight_spanning_tree(good))


def test_junction_tree_evidence_and_pairs():
    m = sprinkler_network()
    jt = JunctionTree(m)
    jt.calibrate(evidence={3: 1})
    assert jt.marginal([2]).table == pytest.approx(m.brute_marginal([2], {3: 1}).table)
    assert jt.evidence_probability() == pytest.approx(m.brute_marginal([3]).table[1])
    jt.calibrate()
    pair = jt.marginal([1, 2])
    want = m.brute_marginal([1, 2])
    assert np.allclose(pair.table, want.table if pair.vars == want.vars else want.table.T)


def test_junction_tree_map_matches_brute_force():
    m = random_factor_model(9, 11, rng=np.random.default_rng(13))
    jt = JunctionTree(m)
    jt.calibrate(mode="max")
    a, val = jt.map_assignment()
    _, best = m.brute_map()
    assert val == pytest.approx(best)
    assert m.score(a) == pytest.approx(best)


def test_junction_tree_handles_disconnected_model():
    a = chain(4, rng=np.random.default_rng(14))
    b = chain(3, rng=np.random.default_rng(15))
    cards = {**a.cards, **{v + 10: c for v, c in b.cards.items()}}
    fs = list(a.factors) + [Factor([v + 10 for v in f.vars], f.table) for f in b.factors]
    from graphical_inference import DiscreteModel
    m = DiscreteModel(cards, fs)
    jt = JunctionTree(m)
    jt.calibrate()
    assert jt.log_partition() == pytest.approx(np.log(m.brute_partition()))
    assert np.allclose(jt.marginal([11]).table, m.brute_marginal([11]).table)


# ---------------- sampling ----------------
def test_gibbs_approaches_exact_marginals():
    m = ising_grid(3, 3, 0.4, rng=np.random.default_rng(16))
    est = gibbs_marginals(m, n_sweeps=4000, rng=np.random.default_rng(0))
    exact = {v: m.brute_marginal([v]).table for v in m.variables}
    assert max_err(est, exact) < 0.05

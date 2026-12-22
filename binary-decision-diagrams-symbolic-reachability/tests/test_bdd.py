import itertools

import numpy as np
import pytest

from decision_diagrams import (
    BDD,
    FALSE,
    TRUE,
    Sifter,
    achilles_function,
    adder_outputs,
    network_reliability,
    queens,
    sift,
)


def random_function(bdd: BDD, rng: np.random.Generator, depth: int) -> int:
    if depth == 0:
        return bdd.var(int(rng.integers(bdd.num_vars)))
    a = random_function(bdd, rng, depth - 1)
    b = random_function(bdd, rng, depth - 1)
    op = [bdd.and_, bdd.or_, bdd.xor, bdd.implies][int(rng.integers(4))]
    return op(a, b)


def table(bdd: BDD, f: int) -> list[bool]:
    return [bdd.evaluate(f, bits) for bits in itertools.product((0, 1), repeat=bdd.num_vars)]


def test_canonicity_of_equivalent_formulas():
    bdd = BDD(3)
    x, y, z = (bdd.var(i) for i in range(3))
    assert bdd.not_(bdd.and_(x, y)) == bdd.or_(bdd.not_(x), bdd.not_(y))
    assert bdd.and_(x, bdd.or_(y, z)) == bdd.or_(bdd.and_(x, y), bdd.and_(x, z))
    assert bdd.or_(x, bdd.not_(x)) == TRUE
    assert bdd.xor(z, z) == FALSE


def test_count_and_iteration_match_truth_table():
    rng = np.random.default_rng(1)
    for _ in range(20):
        bdd = BDD(6)
        f = random_function(bdd, rng, 3)
        truth = table(bdd, f)
        assert bdd.count(f) == sum(truth)
        models = list(bdd.iter_sat(f, range(6)))
        assert len(models) == sum(truth)
        assert all(bdd.evaluate(f, m) for m in models)


def test_quantifiers_restrict_and_relational_product():
    rng = np.random.default_rng(2)
    for _ in range(20):
        bdd = BDD(5)
        f, g = random_function(bdd, rng, 3), random_function(bdd, rng, 3)
        f0, f1 = bdd.restrict(f, {2: False}), bdd.restrict(f, {2: True})
        assert bdd.exists(f, [2]) == bdd.or_(f0, f1)
        assert bdd.forall(f, [2]) == bdd.and_(f0, f1)
        assert bdd.and_exists(f, g, [0, 3]) == bdd.exists(bdd.and_(f, g), [0, 3])


def test_compose_is_simultaneous():
    bdd = BDD(3)
    x, y = bdd.var(0), bdd.var(1)
    f = bdd.and_(x, bdd.not_(y))
    swapped = bdd.rename(f, {0: 1, 1: 0})
    assert swapped == bdd.and_(y, bdd.not_(x))


def test_count_rejects_uncovered_support():
    bdd = BDD(3)
    with pytest.raises(ValueError):
        bdd.count(bdd.var(2), [0, 1])


def test_adjacent_swaps_preserve_functions_and_invariants():
    rng = np.random.default_rng(3)
    bdd = BDD(7)
    roots = [random_function(bdd, rng, 4) for _ in range(3)]
    before = [table(bdd, f) for f in roots]
    sifter = Sifter(bdd, roots)
    for level in rng.integers(0, 6, size=80):
        sifter.swap(int(level))
        bdd.check_invariants()
        assert bdd.live_nodes() == bdd.size(*roots)
    assert [table(bdd, f) for f in roots] == before


def test_sifting_recovers_linear_size_for_paired_function():
    pairs = 7
    bdd = BDD(2 * pairs)
    f = achilles_function(bdd, pairs)
    assert bdd.size(f) == 2 ** (pairs + 1) - 2
    truth = table(bdd, f)
    assert sift(bdd, [f]) == 2 * pairs
    assert table(bdd, f) == truth
    bdd.check_invariants()


def test_operations_remain_correct_after_reordering():
    bdd = BDD(8)
    f = achilles_function(bdd, 4)
    sift(bdd, [f])
    assert achilles_function(bdd, 4) == f
    assert bdd.count(f) == 2**8 - 3**4


@pytest.mark.parametrize("n,solutions", [(1, 1), (3, 0), (4, 2), (5, 10), (6, 4)])
def test_queens_solution_counts(n, solutions):
    bdd, f = queens(n)
    assert bdd.count(f) == solutions


def test_adder_equivalence_and_fault_detection():
    width = 6
    bdd = BDD(2 * width)
    a, b = list(range(0, 2 * width, 2)), list(range(1, 2 * width, 2))
    ripple = adder_outputs(bdd, a, b, "ripple")
    assert adder_outputs(bdd, a, b, "lookahead") == ripple
    broken = adder_outputs(bdd, a, b, "ripple", faulty_bit=2)
    miter = bdd.or_(*[bdd.xor(p, q) for p, q in zip(ripple, broken)])
    witness = bdd.pick(miter, range(2 * width))
    assert witness is not None
    assert witness[a[2]] != witness[b[2]]
    x = sum(witness[v] << i for i, v in enumerate(a))
    y = sum(witness[v] << i for i, v in enumerate(b))
    assert sum(bdd.evaluate(f, witness) << i for i, f in enumerate(ripple)) == x + y


def test_network_reliability_matches_enumeration():
    edges = [("s", "a"), ("s", "b"), ("a", "b"), ("a", "t"), ("b", "t"), ("a", "c")]
    probs = [0.9, 0.8, 0.5, 0.7, 0.6, 0.4]
    exact = 0.0
    for alive in itertools.product((False, True), repeat=len(edges)):
        seen = {"s"}
        for _ in edges:
            for (u, v), up in zip(edges, alive):
                if up and (u in seen or v in seen):
                    seen |= {u, v}
        if "t" in seen:
            exact += float(np.prod([p if up else 1 - p for p, up in zip(probs, alive)]))
    assert network_reliability(edges, probs, "s", "t") == pytest.approx(exact, abs=1e-12)

import random
from fractions import Fraction

import pytest

from groebner_basis import (
    Poly, buchberger, divide, elimination_ideal, groebner_basis, ideal_membership,
    ideals_equal, is_groebner_basis, is_inconsistent, is_three_colorable, minimize, parse,
    quotient_dimension, reduce_poly, s_polynomial, solve_system, standard_monomials,
)
from groebner_basis.monomials import get_order

XYZ = ["x", "y", "z"]
XY = ["x", "y"]


def P(s, names=XYZ, order="grevlex"):
    return parse(s, names, order)


def test_parser_and_arithmetic():
    p = P("(x+y)^2 - x^2 - 2*x*y - y^2")
    assert p.is_zero()
    q = P("1/2*x*y + 3")
    assert q.terms[(1, 1, 0)] == Fraction(1, 2)
    assert (q * 2).terms[(0, 0, 0)] == 6
    assert P("x - x") == 0


def test_parser_errors():
    with pytest.raises(ValueError):
        P("x + w")
    with pytest.raises(ValueError):
        P("x^")
    with pytest.raises(ValueError):
        P("(x + 1")


def test_monomial_orders():
    lex, grlex, grevlex = get_order("lex"), get_order("grlex"), get_order("grevlex")
    assert lex((1, 0, 0)) > lex((0, 5, 5))
    assert grlex((0, 5, 5)) > grlex((1, 0, 0))
    # grevlex vs grlex differ: x*z vs y^2 in (x,y,z)
    assert grlex((1, 0, 1)) > grlex((0, 2, 0))
    assert grevlex((0, 2, 0)) > grevlex((1, 0, 1))
    with pytest.raises(ValueError):
        get_order("nope")


def test_leading_terms_depend_on_order():
    p = P("x*z + y^2", order="grlex")
    assert p.lm() == (1, 0, 1)
    assert p.with_order("grevlex").lm() == (0, 2, 0)


def test_division_identity():
    f = P("x^2*y + x*y^2 + y^2")
    divs = [P("x*y - 1"), P("y^2 - 1")]
    qs, r = divide(f, divs)
    recon = r
    for q, g in zip(qs, divs):
        recon = recon + q * g
    assert recon == f
    # classic textbook remainder x + y + 1
    assert r == P("x + y + 1")


def test_s_polynomial_cancels_leading_terms():
    f, g = P("x^3 - 2*x*y"), P("x^2*y - 2*y^2 + x")
    s = s_polynomial(f.with_order("grlex"), g.with_order("grlex"))
    assert s == P("-x^2", order="grlex")


def test_cox_little_oshea_example_lex():
    # <x^2+y^2+z^2-1, x^2+z^2-y, x-z> has reduced lex basis known from Cox-Little-O'Shea
    gens = P("x^2 + y^2 + z^2 - 1"), P("x^2 + z^2 - y"), P("x - z")
    gb = groebner_basis(gens, "lex")
    assert is_groebner_basis(gb)
    expected = {P("x - z", order="lex"), P("y - 2*z^2", order="lex"), P("z^4 + 1/2*z^2 - 1/4", order="lex")}
    assert set(gb) == expected


@pytest.mark.parametrize("order", ["lex", "grlex", "grevlex"])
def test_basis_satisfies_buchberger_criterion(order):
    gens = [P("x^2 + y*z - 1"), P("y^2 + x*z - 2"), P("z^2 + x*y - 3")]
    gb = groebner_basis(gens, order)
    assert is_groebner_basis(gb)
    for g in gens:
        assert reduce_poly(g.with_order(order), gb).is_zero()


def test_criteria_do_not_change_reduced_basis():
    gens = [P("x^2 + y*z - 1"), P("y^2 + x*z - 2"), P("z^2 + x*y - 3")]
    a = groebner_basis(gens, "grevlex", use_criteria=True)
    b = groebner_basis(gens, "grevlex", use_criteria=False)
    assert set(a) == set(b)
    _, sa = buchberger(gens, "grevlex", True, return_stats=True)
    _, sb = buchberger(gens, "grevlex", False, return_stats=True)
    assert sa.pairs_considered <= sb.pairs_considered
    assert sa.pairs_skipped_product + sa.pairs_skipped_chain > 0


def test_reduced_basis_is_unique_across_generator_permutations():
    rng = random.Random(7)
    gens = [P("x^2 - y"), P("x*y - z"), P("y^2 - x*z + 1")]
    ref = set(groebner_basis(gens, "lex"))
    for _ in range(4):
        rng.shuffle(gens)
        assert set(groebner_basis(gens, "lex")) == ref


def test_ideal_membership():
    gens = [P("x*y - z"), P("y*z - x")]
    inside = P("x*y*y - z*y") + P("z*(y*z - x)")
    assert ideal_membership(inside, gens)
    assert not ideal_membership(P("x + y + z"), gens)


def test_ideals_equal_with_different_generators():
    a = [P("x + y"), P("x - y")]
    b = [P("x"), P("y")]
    assert ideals_equal(a, b)
    assert not ideals_equal(a, [P("x")])


def test_inconsistent_system():
    assert is_inconsistent([P("x*y - 1"), P("x"), P("y^2 + z")])
    assert not is_inconsistent([P("x*y - 1")])


def test_elimination_ideal_implicitization():
    # twisted cubic (t,t^2,t^3): variables order t > x > y > z
    names = ["t", "x", "y", "z"]
    gens = [parse(s, names) for s in ("x - t", "y - t^2", "z - t^3")]
    el = elimination_ideal(gens, 1)
    assert set(el) == {parse("x^2 - y", names), parse("x*y - z", names),
                       parse("x*z - y^2", names), parse("y^3 - z^2", names)}
    for g in el:
        assert 0 not in g.variables_used()
        pt = [2, 2, 4, 8]  # t=2 -> (x,y,z) = (2,4,8)
        assert g.evaluate(pt) == 0


def test_quotient_dimension_counts_solutions():
    # intersection of two circles-like system: 2 * 2 = 4 solutions by Bezout
    gens = [P("x^2 + y^2 - 4", XY), P("x*y - 1", XY)]
    assert quotient_dimension(gens) == 4
    assert quotient_dimension([P("x*y", XY)]) is None
    assert quotient_dimension([P("x", XY), P("x - 1", XY)]) == 0


def test_standard_monomials_monomial_ideal():
    gens = [P("x^2", XY), P("y^3", XY), P("x*y", XY)]
    gb = groebner_basis(gens)
    sm = standard_monomials(gb)
    assert sorted(sm) == [(0, 0), (0, 1), (0, 2), (1, 0)]


def test_solve_system_circle_line():
    sols = solve_system([P("x^2 + y^2 - 5", XY), P("x - 2*y + 0", XY)])
    assert len(sols) == 2
    for s in sols:
        assert abs(s[0] - 2 * s[1]) < 1e-6
        assert abs(s[0] ** 2 + s[1] ** 2 - 5) < 1e-6
    pts = sorted((round(s[0].real), round(s[1].real)) for s in sols)
    assert pts == [(-2, -1), (2, 1)]


def test_solve_system_three_variables():
    gens = [P("x + y + z - 6"), P("x*y + y*z + z*x - 11"), P("x*y*z - 6")]
    sols = solve_system(gens)
    assert len(sols) == 6
    vals = sorted({round(s[0].real) for s in sols})
    assert vals == [1, 2, 3]
    for s in sols:
        assert all(abs(g.evaluate(s)) < 1e-6 for g in gens)


def test_solve_inconsistent_and_positive_dim():
    assert solve_system([P("x", XY), P("x - 1", XY)]) == []
    with pytest.raises(ValueError):
        solve_system([P("x*y", XY)])


def test_three_coloring():
    triangle = [(0, 1), (1, 2), (0, 2)]
    k4 = triangle + [(0, 3), (1, 3), (2, 3)]
    assert is_three_colorable(3, triangle)
    assert not is_three_colorable(4, k4)
    c5 = [(i, (i + 1) % 5) for i in range(5)]
    assert is_three_colorable(5, c5)


def test_minimize_removes_redundant():
    b = [P("x^2 - 1"), P("x^3 - x"), P("y - 1")]
    m = minimize(b)
    assert len(m) == 2

import random

import pytest

from regex_automata import (Alphabet, Backtracker, CharSet, Regex, RegexSyntaxError,
                            StepLimitExceeded, UnsupportedOperator, derivative_dfa,
                            derive, language_size, parse, thompson)

CASES = [
    ("a", ["a"], ["", "b", "aa"]),
    ("ab*c", ["ac", "abc", "abbbc"], ["ab", "c", "abcc"]),
    ("(a|b)*abb", ["abb", "aabb", "babb"], ["ab", "abba", ""]),
    ("a{2,3}", ["aa", "aaa"], ["a", "aaaa"]),
    ("[a-c]+\\d?", ["abc1", "cab"], ["", "d1", "a12"]),
    ("[^ab]x", ["cx", "1x"], ["ax", "bx", "x"]),
    ("(ab|a)(bc|c)?", ["abc", "ac", "ab", "a"], ["bc", "abcc"]),
    ("", [""], ["a"]),
    ("a?b?c?", ["", "ac", "abc"], ["ca"]),
    (".\\.", ["a.", "1."], ["ab", "\n."]),
]
ENGINE_NAMES = ["dfa", "nfa", "derivative", "backtrack"]


@pytest.mark.parametrize("engine", ENGINE_NAMES)
@pytest.mark.parametrize("pattern,good,bad", CASES)
def test_engines_agree_on_fixed_cases(engine, pattern, good, bad):
    r = Regex(pattern, engine)
    assert all(r.fullmatch(s) for s in good)
    assert not any(r.fullmatch(s) for s in bad)


def test_charset_algebra():
    a, b = CharSet.span("a", "m"), CharSet.span("h", "z")
    assert a.intersect(b) == CharSet.span("h", "m")
    assert a.union(b) == CharSet.span("a", "z")
    assert a.complement().complement() == a
    assert a.difference(b) == CharSet.span("a", "g")
    assert "q" in b and "q" not in a
    assert CharSet.any().complement().is_empty()


def test_alphabet_partition_is_coarsest_and_total():
    sets = [CharSet.span("a", "m"), CharSet.span("h", "z")]
    alpha = Alphabet(sets)
    assert len(alpha) == 4  # a-g, h-m, n-z, everything else
    assert sum(alpha.class_size(c) for c in range(len(alpha))) == 0x110000
    assert alpha.classify("b") != alpha.classify("i") != alpha.classify("p")
    assert alpha.classify("!") == alpha.classify("中")


def test_parser_errors():
    for bad in ["(", "a)", "*a", "[a", "a{", "a{3,1}", "\\"]:
        with pytest.raises(RegexSyntaxError):
            parse(bad)


def test_thompson_state_bound():
    node = parse("(a|b)*abb(c|d)+")
    assert thompson(node).n_states <= 2 * node.size()


def test_thompson_rejects_extended_operators():
    with pytest.raises(UnsupportedOperator):
        thompson(parse("a&b"))


def random_regex(rng: random.Random, depth: int) -> str:
    if depth == 0 or rng.random() < 0.2:
        return rng.choice(["a", "b", "c", "[ab]", "."])
    kind = rng.choice(["cat", "alt", "star", "plus", "opt"])
    if kind == "cat":
        return random_regex(rng, depth - 1) + random_regex(rng, depth - 1)
    if kind == "alt":
        return "(" + random_regex(rng, depth - 1) + "|" + random_regex(rng, depth - 1) + ")"
    op = {"star": "*", "plus": "+", "opt": "?"}[kind]
    return "(" + random_regex(rng, depth - 1) + ")" + op


def test_random_differential_all_engines():
    rng = random.Random(7)
    for _ in range(60):
        pat = random_regex(rng, 4)
        engines = [Regex(pat, e) for e in ENGINE_NAMES]
        for _ in range(25):
            s = "".join(rng.choice("abc") for _ in range(rng.randint(0, 8)))
            results = {e.engine: e.fullmatch(s) for e in engines}
            assert len(set(results.values())) == 1, (pat, s, results)


def test_minimisation_hopcroft_equals_moore_and_is_idempotent():
    rng = random.Random(11)
    for _ in range(40):
        r = Regex(random_regex(rng, 4))
        raw = r.nfa.to_dfa()
        h, m = raw.minimize(), raw.minimize_moore()
        assert h.n_states == m.n_states <= raw.n_states
        assert h.equivalent(raw)
        assert h.minimize().trans == h.trans  # canonical form is a fixed point


def test_minimal_dfa_size_known_language():
    # third-from-last symbol is 'a': 2^3 live states plus one dead state for
    # characters outside {a, b}
    r = Regex("[ab]*a[ab][ab]")
    assert r.dfa.n_states == 9
    assert len(r.dfa.live_states() & r.dfa.reachable()) == 8


def test_derivative_dfa_matches_nfa_dfa_language():
    rng = random.Random(3)
    for _ in range(25):
        r = Regex(random_regex(rng, 4))
        dd = derivative_dfa(r.node).minimize()
        assert dd.equivalent(r.dfa)
        assert dd.n_states == r.dfa.n_states


def test_derivatives_finite_for_nested_stars():
    node = parse("((a|b)*c*)*(ab|ba)*")
    assert derivative_dfa(node).n_states < 60


def test_extended_operators_intersection_and_complement():
    r = Regex("(a|b)*&~((a|b)*aa(a|b)*)")  # no two consecutive a's
    assert r.fullmatch("abab") and r.fullmatch("") and not r.fullmatch("baab")
    assert not r.fullmatch("abc")
    # counting: Fibonacci growth, F(n+2)
    counts = [r.dfa.count_words(n) for n in range(1, 9)]
    assert counts == [2, 3, 5, 8, 13, 21, 34, 55]


def test_de_morgan_equivalence():
    lhs = Regex("~(a*|b*)")
    rhs = Regex("~(a*)&~(b*)")
    assert lhs.equivalent(rhs)


def test_equivalence_and_counterexample():
    assert Regex("(a|b)*").equivalent(Regex("(a*b*)*"))
    assert Regex("(a|b)*abb").equivalent(Regex("(a|b)*a(b)(b)"))
    ce = Regex("a*").dfa.counterexample(Regex("a*a?").dfa)
    assert ce is None
    ce = Regex("(ab)*").dfa.counterexample(Regex("(ab)*a?").dfa)
    assert ce == "a"


def test_shortest_accepted_and_emptiness():
    assert Regex("a{3}b|cc").dfa.shortest_accepted() == "cc"
    assert Regex("a&b").dfa.is_empty()
    assert Regex("~(a)").dfa.shortest_accepted() == ""
    assert Regex("a*").dfa.complement().shortest_accepted() is not None
    assert Regex(".*").dfa.is_universal() is False  # '.' excludes newline
    assert Regex("~(a&b)").dfa.is_universal()


def test_subset_and_boolean_ops():
    a, b = Regex("a+").dfa, Regex("a*").dfa
    assert a.is_subset_of(b) and not b.is_subset_of(a)
    assert a.union(b).equivalent(b)
    assert a.intersection(b).equivalent(a)
    assert b.difference(a).shortest_accepted() == ""


def test_count_words_and_finiteness():
    assert language_size("[ab]{3}", 3) == 8
    assert language_size("\\d{2}", 2) == 100
    assert language_size("a*", 5) == 1
    assert Regex("a{1,3}b?").dfa.is_finite_language()
    assert not Regex("a*b").dfa.is_finite_language()


def test_search_leftmost_longest():
    r = Regex("ab*|b+")
    assert r.search("xxabbbyb") == (2, 6)
    assert r.search("zzz") is None
    assert Regex("a*").search("baa") == (0, 0)
    assert Regex("\\d+").findall("a12b345c6") == ["12", "345", "6"]
    assert Regex("[a-z]+@[a-z]+\\.com").findall("hi bob@site.com, x@y.org z@w.com") == [
        "bob@site.com", "z@w.com"]


def test_unicode_and_negated_classes():
    r = Regex("[^a]+")
    assert r.fullmatch("中文") and not r.fullmatch("ba")
    assert Regex("\\w+").fullmatch("snake_case9")


def test_backtracking_blowup_vs_automata():
    pat = parse("(a|aa)*b")
    text = "a" * 18
    bt = Backtracker(pat)
    assert bt.fullmatch(text) is False
    small = bt.steps
    bt2 = Backtracker(pat)
    bt2.fullmatch("a" * 12)
    assert small > 10 * bt2.steps  # exponential growth
    assert Regex("(a|aa)*b").fullmatch(text) is False
    with pytest.raises(StepLimitExceeded):
        Backtracker(pat, step_limit=1000).fullmatch("a" * 30)


def test_derive_simple_identities():
    node = parse("ab")
    d = derive(node, ord("a"))
    assert d == parse("b")
    assert derive(d, ord("c")).kind == "empty"

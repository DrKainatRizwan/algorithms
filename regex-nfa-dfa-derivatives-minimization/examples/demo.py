"""Demo: compare the regex engines, minimise automata and use boolean operators."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from regex_automata import Backtracker, Regex, derivative_dfa, parse  # noqa: E402
from regex_automata.derivatives import derivative_chain  # noqa: E402


def main() -> None:
    print("== 1. Engines agree; automaton sizes ==")
    for pat in ["(a|b)*abb", "[ab]*a[ab]{3}", "(0|1(01*0)*1)*", "\\d{1,3}(\\.\\d{1,3}){3}"]:
        r = Regex(pat)
        raw = r.nfa.to_dfa()
        print(f"{pat:28s} NFA={r.nfa.n_states:3d}  subset-DFA={raw.n_states:4d}  "
              f"minimal={r.dfa.n_states:4d}  (Moore={raw.minimize_moore().n_states})")

    print("\n== 2. Multiples of 3 in binary: (0|1(01*0)*1)* ==")
    r = Regex("(0|1(01*0)*1)*")
    ok = all(r.fullmatch(format(n, "b")) == (n % 3 == 0) for n in range(1, 500))
    print("matches exactly the binary strings of multiples of 3 (1..499):", ok)

    print("\n== 3. Derivatives of (ab|a)(bc|c)? on 'abc' ==")
    for step, d in zip("^abc", derivative_chain(parse("(ab|a)(bc|c)?"), "abc")):
        print(f"  after {step!r}: {d}")

    print("\n== 4. Intersection / complement (no NFA needed) ==")
    no_aa = Regex("(a|b)*&~((a|b)*aa(a|b)*)")
    print("binary words with no 'aa', counts for n=1..10:",
          [no_aa.dfa.count_words(n) for n in range(1, 11)])
    print("minimal DFA states:", no_aa.dfa.n_states)
    print("De Morgan holds:", Regex("~(a*|b*)").equivalent(Regex("~(a*)&~(b*)")))
    print("(a|b)* == (a*b*)*:", Regex("(a|b)*").equivalent(Regex("(a*b*)*")))
    print("counterexample (ab)* vs (ab)*a?:", repr(Regex("(ab)*").dfa.counterexample(Regex("(ab)*a?").dfa)))

    print("\n== 5. Leftmost-longest search ==")
    text = "contact: bob@site.com, eve@mail.com; call 555 and 1234"
    print(Regex("[a-z]+@[a-z]+\\.com").findall(text), Regex("\\d+").findall(text))

    print("\n== 6. Catastrophic backtracking vs automata, pattern (a|aa)*b ==")
    pat = parse("(a|aa)*b")
    nfa_re, dfa_re = Regex("(a|aa)*b", "nfa"), Regex("(a|aa)*b", "dfa")
    print(f"{'n':>4} {'backtrack steps':>16} {'backtrack s':>12} {'NFA s':>10} {'DFA s':>10}")
    for n in (10, 16, 22, 26):
        text = "a" * n
        bt = Backtracker(pat)
        t = time.perf_counter(); bt.fullmatch(text); tb = time.perf_counter() - t
        t = time.perf_counter(); nfa_re.fullmatch(text); tn = time.perf_counter() - t
        t = time.perf_counter(); dfa_re.fullmatch(text); td = time.perf_counter() - t
        print(f"{n:4d} {bt.steps:16d} {tb:12.4f} {tn:10.6f} {td:10.6f}")

    print("\n== 7. Derivative DFA vs subset construction ==")
    for pat in ["((a|b)*c*)*(ab|ba)*", "(a|b)*a(a|b){6}"]:
        t = time.perf_counter(); d1 = derivative_dfa(parse(pat)); t1 = time.perf_counter() - t
        t = time.perf_counter(); d2 = Regex(pat).nfa.to_dfa(); t2 = time.perf_counter() - t
        print(f"{pat:24s} derivative {d1.n_states:4d} states ({t1*1e3:6.1f} ms) | "
              f"subset {d2.n_states:4d} states ({t2*1e3:6.1f} ms) | "
              f"minimal {d1.minimize().n_states}")


if __name__ == "__main__":
    main()

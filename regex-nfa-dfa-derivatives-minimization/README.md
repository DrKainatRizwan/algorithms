# Regular-Expression Engines: Thompson NFA, Subset Construction, Hopcroft Minimisation and Brzozowski Derivatives

## Overview

A from-scratch regular-expression library built on automata theory rather than
backtracking. A pattern is parsed into a normalised syntax tree and can then be
executed by four interchangeable engines:

| Engine | Idea | Match time |
|--------|------|-----------|
| `nfa` | Thompson construction, set-of-states simulation | O(n·m) |
| `dfa` | subset construction + Hopcroft minimisation | O(n) after compile |
| `derivative` | Brzozowski derivatives, no automaton needed | O(n·cost of derivative) |
| `backtrack` | depth-first search (baseline) | exponential worst case |

Beyond matching, the DFA layer offers language equivalence with shortest
counterexamples, subset tests, union/intersection/difference, shortest accepted
word, finiteness tests and exact counting of accepted words of a given length.
The pattern dialect adds `&` (intersection) and `~` (complement), which the
derivative engine supports natively.

## How it works

* **Character sets** (`charset.py`) are interval lists over all of Unicode. An
  `Alphabet` partitions code points into the coarsest classes that no
  character set in the pattern can distinguish, so a DFA over `\w`, `.` or
  `[^a]` has a handful of columns, not 1.1 million.
* **Parser** (`parser.py`): recursive descent with `| & ~ * + ? {m,n}`, classes,
  escapes and groups. Bounded repetition is expanded at parse time.
* **Thompson NFA** (`nfa.py`): each syntax node contributes at most two states
  and ε-edges; simulation keeps the ε-closure of the current state set.
* **Subset construction + minimisation** (`dfa.py`): Hopcroft's partition
  refinement (smaller-half splitter rule); Moore's algorithm is included as an
  independent cross-check. States are renumbered by BFS so minimal DFAs have a
  canonical form.
* **Derivatives** (`derivatives.py`): `D_c(r)` is computed structurally; smart
  constructors in `ast.py` normalise modulo associativity, commutativity and
  idempotence of `|`/`&`, which keeps the set of derivatives finite (Owens,
  Reppy & Turon).
* **Backtracker** (`backtrack.py`): continuation-passing baseline with a step
  counter, to show catastrophic behaviour on patterns like `(a|aa)*b`.

## Complexity

Let `m` be the pattern size, `n` the text length, `k` the number of alphabet
classes and `s` the number of DFA states.

| Operation | Time | Space |
|-----------|------|-------|
| Thompson construction | O(m) | O(m) states |
| NFA simulation | O(n·m) | O(m) |
| Subset construction | O(k·2^m) worst, usually far less | O(2^m) |
| Hopcroft minimisation | O(k·s·log s) | O(k·s) |
| DFA match | O(n) | O(1) |
| Equivalence (product) | O(k·s₁·s₂) | O(s₁·s₂) |
| Count words of length ℓ | O(ℓ·k·s) | O(s) |

## Usage

```python
from regex_automata import Regex

r = Regex(r"[a-z]+@[a-z]+\.com")
r.fullmatch("bob@site.com")                 # True
r.findall("bob@site.com, x@y.org")          # ['bob@site.com']

no_aa = Regex("(a|b)*&~((a|b)*aa(a|b)*)")   # words over {a,b} without 'aa'
no_aa.dfa.count_words(10)                   # 144 (Fibonacci)
Regex("(a|b)*").equivalent(Regex("(a*b*)*"))  # True
Regex("(ab)*").dfa.counterexample(Regex("(ab)*a?").dfa)  # 'a'
```

## Results

Output of `python examples/demo.py` (state counts include the dead state
reached by characters outside the pattern's alphabet):

```
(a|b)*abb                    NFA= 16  subset-DFA=   6  minimal=   5  (Moore=5)
[ab]*a[ab]{3}                NFA= 20  subset-DFA=  18  minimal=  17  (Moore=17)
(0|1(01*0)*1)*               NFA= 28  subset-DFA=   8  minimal=   4  (Moore=4)
\d{1,3}(\.\d{1,3}){3}        NFA= 90  subset-DFA=  17  minimal=  17  (Moore=17)
```

`(0|1(01*0)*1)*` accepts exactly the binary multiples of 3 (checked for
1..499). Words over `{a,b}` with no `aa` number 2, 3, 5, 8, 13, 21, 34, 55, 89,
144 for lengths 1..10 and need only 3 DFA states.

Catastrophic backtracking on `(a|aa)*b` against `a`ⁿ (no match possible):

| n | backtrack steps | backtrack (s) | NFA (s) | DFA (s) |
|---|-----------------|---------------|---------|---------|
| 10 | 1,537 | 0.0010 | 0.000057 | 0.000111 |
| 16 | 27,665 | 0.0166 | 0.000076 | 0.000005 |
| 22 | 496,513 | 1.1492 | 0.000107 | 0.000008 |
| 26 | 3,403,180 | 3.0877 | 0.000119 | 0.000010 |

Step counts grow by ≈φⁿ (Fibonacci), while the automata stay linear. For
`(a|b)*a(a|b){6}` the derivative construction yields 129 minimal states, the
exponential lower bound for "6th-from-last is a" (2⁷ plus a dead state).

## Running

```
python -m pytest -q          # 60 tests
python examples/demo.py
```

## References

* J. A. Brzozowski, "Derivatives of Regular Expressions", *J. ACM* 11(4), 1964.
* K. Thompson, "Regular Expression Search Algorithm", *CACM* 11(6), 1968.
* J. E. Hopcroft, "An n log n algorithm for minimizing states in a finite automaton", 1971.
* S. Owens, J. Reppy, A. Turon, "Regular-expression derivatives re-examined", *JFP* 19(2), 2009.
* R. Cox, "Regular Expression Matching Can Be Simple and Fast", 2007.
* J. Hopcroft, R. Motwani, J. Ullman, *Introduction to Automata Theory, Languages, and Computation*.

---

**Author:** Dr. Kainat Rizwan

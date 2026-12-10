# Gröbner Bases and Buchberger's Algorithm for Polynomial Ideals

## Overview
A from-scratch implementation of Gröbner basis computation over the rationals, using only the standard library (exact `Fraction` arithmetic) and NumPy (for numerical root finding). It includes sparse multivariate polynomials with a parser, lex / grlex / grevlex monomial orders, multivariate division, Buchberger's algorithm with the product and chain criteria, minimal and reduced bases, and applications: ideal membership, elimination/implicitisation, quotient-ring dimension, solving zero-dimensional systems and graph 3-colouring.

## How it works
1. **Monomial orders** (`monomials.py`): monomials are exponent tuples; each order is a sort key.
2. **Division** (`division.py`): repeatedly cancel the leading term using the first divisor whose leading monomial divides it, otherwise move the term to the remainder.
3. **Buchberger** (`buchberger.py`): start from the generators, form S-polynomials `S(f,g) = (L/lt f) f - (L/lt g) g` for pairs with `L = lcm(lm f, lm g)`, reduce them, and add non-zero remainders until every pair reduces to 0. Pairs are processed by smallest lcm (normal strategy). Pairs with coprime leading monomials (product criterion) and pairs covered by a third element (chain criterion) are skipped.
4. **Minimise / reduce**: remove redundant leading monomials, make elements monic and interreduce, giving the unique reduced basis.
5. **Applications** (`applications.py`): membership is a normal-form test; a lex basis gives elimination ideals and a triangular system solved by back substitution with `numpy.roots`; the quotient dimension is the count of standard monomials; 3-colourability of a graph is encoded with `x^3 - 1` and `x^2 + xy + y^2` and decided by whether the basis is `{1}`.

## Complexity
Buchberger is doubly exponential in the number of variables in the worst case (degrees of basis elements up to `2(d^2/2 + d)^(2^(n-1))`); grevlex typically behaves far better than lex. Space is dominated by the basis and the pair list (`O(m^2)` pairs for `m` basis elements). Coefficient growth is controlled by exact rational arithmetic and monic normalisation.

## Usage
```python
from groebner_basis import parse, groebner_basis, solve_system

names = ["x", "y", "z"]
gens = [parse(s, names) for s in ("x^2 + y^2 + z^2 - 1", "x^2 + z^2 - y", "x - z")]
for g in groebner_basis(gens, "lex"):
    print(g.to_string(names))
# x - z
# y - 2*z^2
# z^4 + 1/2*z^2 - 1/4
```

## Results (from `python examples/demo.py`)
| System | Criteria | Pairs popped | Zero reductions | Time |
|--------|----------|-------------:|----------------:|-----:|
| cyclic-3 | off | 3 | 3 | 1.2 ms |
| cyclic-3 | on | 3 | 0 | 0.5 ms |
| cyclic-4 | off | 21 | 18 | 14.9 ms |
| cyclic-4 | on | 21 | 5 | 7.0 ms |

The criteria discard useless pairs before any reduction (cyclic-4: 13 of 18 wasted reductions avoided, about 2x faster). The system `x+y+z=6, xy+yz+zx=11, xyz=6` yields 6 solutions (permutations of 1,2,3). Graph 3-colouring: K4 not colourable, 5-cycle colourable, 5-wheel not colourable (about 380 ms).

Run the tests with `python -m pytest -q` (23 tests).

## References
- B. Buchberger, *Ein Algorithmus zum Auffinden der Basiselemente des Restklassenringes nach einem nulldimensionalen Polynomideal*, PhD thesis, Innsbruck, 1965.
- D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*, Springer, 4th ed., 2015.
- B. Buchberger, "A criterion for detecting unnecessary reductions in the construction of Gröbner bases", EUROSAM 1979.
- C. J. Hillar, L. Windfeldt, "Algebraic characterization of uniquely vertex colorable graphs", *J. Comb. Theory B*, 2008.

---

**Author:** Dr. Kainat Rizwan

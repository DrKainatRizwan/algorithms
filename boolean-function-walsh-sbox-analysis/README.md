# Boolean Function and S-box Analysis: Walsh Spectra, Bent Functions and Algebraic Immunity

## Overview
`boolfn_lab` is a from-scratch toolkit (Python 3.12 + numpy) for measuring the cryptographic quality of Boolean functions and S-boxes: fast Walsh-Hadamard and Moebius transforms, nonlinearity, bent functions and their duals, correlation immunity and resiliency, propagation criteria, algebraic immunity with explicit annihilators, and LAT/DDT analysis of vectorial functions (inversion, Gold maps, AES). It also includes Maiorana-McFarland constructions and a Clark-Jacob style cost-function search for balanced functions of high nonlinearity.

## How it works
- **Transforms** (`transforms.py`): the Walsh spectrum `W_f(a) = sum_x (-1)^(f(x)+a.x)` and the ANF (binary Moebius transform) both use an in-place butterfly. Autocorrelation is obtained via Wiener-Khinchin: `r_f = WHT(W_f^2) / 2^n`.
- **Properties** (`properties.py`): nonlinearity `2^(n-1) - max|W|/2`; bent iff `|W| = 2^(n/2)` everywhere (with the dual read off `W/2^(n/2)`); correlation immunity from vanishing of `W` on low-weight masks (Xiao-Massey); algebraic degree from the ANF.
- **Algebraic immunity** (`algebraic.py`): `g` annihilates `f` iff `g` vanishes on `supp(f)`. The monomials of degree <= d evaluated on the support are bit-packed vectors; a GF(2) dependency among them is a nonzero annihilator. AI is the smallest `d` for which `f` or `f+1` has one.
- **S-boxes** (`sbox.py`): LAT columns are WHTs of component functions; the DDT is a histogram of `S(x) xor S(x+a)`. Differential uniformity, nonlinearity, degree and component AI follow. Field inversion, Gold maps and the AES S-box are built on `GF2n` (`gf.py`).
- **Construction** (`construct.py`): Maiorana-McFarland `f(x,y) = x.pi(y) + g(y)` gives bent functions; with `wt(phi(y)) >= t+1` it gives t-resilient functions. A hill climber swaps a 0 and a 1 (keeping balance) to minimise `sum ||W(a)| - 2^(n/2)|^3`.

## Complexity
| Operation | Time | Space |
|---|---|---|
| WHT / ANF / autocorrelation | O(n 2^n) | O(2^n) |
| Nonlinearity, resiliency, bentness | O(n 2^n) | O(2^n) |
| Algebraic immunity (degree d) | O(M^2 · 2^n / 64), M = sum_{k<=d} C(n,k) | O(M 2^n / 8) |
| LAT of an n-bit S-box | O(n 4^n) | O(4^n) |
| DDT | O(4^n) | O(4^n) |

## Usage
```python
from boolfn_lab import inner_product_bent, profile, aes_sbox, sbox_nonlinearity

print(profile(inner_product_bent(8)))
print(sbox_nonlinearity(aes_sbox()))   # 112
```
Run `python examples/demo.py` for the full tour and `python -m pytest -q` for the tests.

## Results (from `examples/demo.py`)
| Function | n | deg | NL | balanced | resiliency | AI |
|---|---|---|---|---|---|---|
| inner-product bent | 8 | 2 | 120 | no | - | 2 |
| Maiorana-McFarland bent | 8 | 4 | 120 | no | - | 4 |
| majority(7) | 7 | 4 | 44 | yes | 0 | 4 |
| 1-resilient MM (5+3) | 8 | 4 | 112 | yes | 1 | 3 |
| random balanced | 8 | 7 | 104 | yes | 0 | 4 |
| hill-climbed balanced | 6 | 5 | 24 | yes | 0 | 3 |
| hill-climbed balanced | 8 | 7 | 112 | yes | 0 | 4 |

- Random 8-variable functions: mean nonlinearity 103.4, maximum 110 over 200 samples (bent bound: 120).
- Fast WHT at n = 10: 0.06 ms versus 6.2 ms for the naive O(4^n) transform, identical output.
- S-boxes: inversion in GF(2^4) has NL 4 / DU 4; inversion and Gold x^3 in GF(2^5) are APN (DU 2) with NL 10 and 12; the AES S-box has NL 112, DU 4, degree 7, and a DDT whose nonzero entries are only 2 and 4.

## References
- O. S. Rothaus, "On bent functions", J. Combin. Theory A 20 (1976).
- C. Carlet, *Boolean Functions for Cryptography and Coding Theory*, Cambridge University Press, 2021.
- T. Siegenthaler, "Correlation-immunity of nonlinear combining functions", IEEE Trans. IT 30 (1984).
- G.-Z. Xiao and J. Massey, "A spectral characterization of correlation-immune combining functions", IEEE Trans. IT 34 (1988).
- W. Meier, E. Pasalic, C. Carlet, "Algebraic attacks and decomposition of Boolean functions", EUROCRYPT 2004.
- J. Clark, J. Jacob, "Two-stage optimisation in the design of Boolean functions", ACISP 2000.
- K. Nyberg, "Differentially uniform mappings for cryptography", EUROCRYPT 1993.

---

**Author:** Dr. Kainat Rizwan

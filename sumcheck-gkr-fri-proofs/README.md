# Succinct Interactive Proofs: Sum-Check, GKR and FRI

## Overview

A verifier with little time can check the work of a powerful but untrusted prover. This project builds the three protocols at the centre of modern proof systems, from the field arithmetic upwards, in pure Python:

| Module | Contents |
|---|---|
| `field.py` | Prime fields (Goldilocks by default), NTT over cosets, multilinear extensions |
| `transcript.py` | SHA-256 Fiat-Shamir transcript and Merkle trees |
| `sumcheck.py` | Linear-time sum-check prover, verifier and an optimal cheating prover |
| `applications.py` | Matrix-product verification, triangle counting, #SAT |
| `gkr.py` | GKR for layered arithmetic circuits with Libra's two-phase prover |
| `fri.py` | FRI low-degree test and a polynomial commitment scheme |

## How it works

**Sum-check.** The prover claims `H = sum over x in {0,1}^v of g(x)`. In round `i` it sends the univariate polynomial obtained by leaving variable `i` free and summing over the rest. The verifier checks `g_i(0) + g_i(1)` against the running claim, draws a random `r_i` and sets the claim to `g_i(r_i)`. After `v` rounds only one evaluation of `g` remains to be checked. A false claim survives with probability at most `v*d/p`. For products of multilinear tables, folding each table after every round makes the prover linear in the table size.

**Applications.** `C = AB` reduces to `C~(r, s) = sum_j A~(r, j) B~(j, s)`, where `~` denotes the multilinear extension. Triangle counting is `6T = sum_{x,y,z} A(x,y) A(y,z) A(x,z)`. #SAT arithmetises each clause as `1 - prod(1 - literal)`.

**GKR.** Each layer of a circuit is a sum over pairs of wires of the layer below, selected by the wiring predicates. A claim about one layer is reduced by two sum-checks (first over the left input, then the right) to claims `W(u)` and `W(v)` about the next. The two are merged with random weights, so the gate weights become `alpha*eq(u, gate) + beta*eq(v, gate)`. At the bottom the verifier evaluates the inputs itself. The prover's bookkeeping tables are filled by one pass over the gates.

**FRI.** A word on a coset of size `n * blowup` is split as `f(x) = e(x^2) + x o(x^2)` and replaced by `e + beta*o`, halving both the domain and the degree bound. Each layer is Merkle-committed. The last polynomial is sent in clear, and random queries check that the folds are consistent.

**Polynomial commitment.** The commitment is the Merkle root of the evaluations of `f`. To prove `f(z) = y`, FRI is run on `q(x)(1 + g x)` with `q = (f - y)/(x - z)` and random `g`; the extra factor enforces `deg q <= n - 2`. The verifier recomputes the queried values from openings of `f`.

## Complexity

`N = 2^v` is the table size, `S` the number of gates, `D` the circuit depth, `n` the degree bound or matrix side, `q` the number of queries.

| Protocol | Prover | Verifier | Proof size |
|---|---|---|---|
| Sum-check (degree d, m factors) | O(N d m) | O(v d^2) plus one evaluation | O(v d) |
| Matrix product | O(n^2) after computing C | O(n^2) | O(log n) |
| Triangle count | O(n^3) | O(n^2) | O(log n) |
| #SAT (m clauses) | O(2^v m^2) | polynomial in formula size | O(v m) |
| GKR | O(S) | O(S + inputs) here | O(D log S) |
| FRI commitment | O(n log n) | O(q log^2 n) hashing | O(q log^2 n) |

The prover uses O(N), O(S) or O(n * blowup) memory respectively.

## Usage

```python
from succinct_proofs import GOLDILOCKS as F, FriParams, PolynomialCommitment, gkr_prove, gkr_verify
from succinct_proofs.gkr import matmul_circuit

circuit = matmul_circuit(4)
inputs = list(range(32))                       # A then B, row-major
outputs, proof = gkr_prove(F, circuit, inputs)
gkr_verify(F, circuit, inputs, outputs, proof)  # raises VerificationError if wrong

scheme = PolynomialCommitment(FriParams(F, degree_bound=64))
root, state = scheme.commit([3, 1, 4, 1, 5])
value, opening = scheme.open(state, z=12345)
scheme.verify(root, 12345, value, opening)
```

Run `python -m pytest -q` and `python examples/demo.py`.

## Results

Output of `examples/demo.py` (Python 3.12; timings depend on the machine).

Matrix-product verification:

| n | multiply (ms) | prove (ms) | verify (ms) | proof (field elements) |
|---|---|---|---|---|
| 16 | 0.7 | 0.5 | 0.5 | 12 |
| 32 | 4.5 | 1.4 | 1.9 | 15 |
| 64 | 33.3 | 5.1 | 6.7 | 18 |

GKR on matrix-product circuits:

| n | gates | evaluate (ms) | prove (ms) | verify (ms) | proof (elements) |
|---|---|---|---|---|---|
| 4 | 112 | 0.0 | 1.8 | 0.7 | 102 |
| 8 | 960 | 0.2 | 11.6 | 2.7 | 194 |
| 16 | 7936 | 1.7 | 87.8 | 17.4 | 316 |

FRI commitment (blowup 8, 30 queries):

| degree bound | commit (ms) | open (ms) | verify (ms) | proof (KiB) | raw coefficients (KiB) |
|---|---|---|---|---|---|
| 256 | 8.0 | 12.9 | 6.0 | 55.1 | 2.0 |
| 1024 | 36.1 | 55.8 | 8.1 | 79.5 | 8.0 |
| 4096 | 163.5 | 243.6 | 10.5 | 107.7 | 32.0 |

Soundness experiments:

- Sum-check over F_97, 6 variables, degree 3: a false claim was accepted in 17.75% of 2000 runs (theory: `1 - (1 - 3/97)^6` = 17.18%).
- FRI with 10 queries against a prover that corrupts a fraction `t` of first-layer leaves: acceptance was 0.630, 0.355 and 0.080 for `t` = 0.047, 0.102 and 0.250 (theory `(1-t)^10`: 0.619, 0.343, 0.056; 200 trials each).

What the numbers show:

- Verifying a 64 x 64 product is about five times faster than computing it.
- The GKR verifier here is **slower than evaluating the circuit**. It evaluates the wiring predicates gate by gate. Real savings need regular wiring with closed-form predicates, or batching of many copies of one circuit. The benefit shown is that the proof is small and intermediate values are never sent.
- At these sizes a FRI proof is larger than the polynomial itself. Its polylogarithmic growth pays off only for much larger degrees.

## Limitations

This is a study implementation, not a production library.

- Challenges come from a 64-bit field. A Fiat-Shamir adversary can retry offline, so deployed systems draw challenges from an extension field.
- FRI query security depends on the proximity regime assumed. The parameters here have not been tuned to a target security level.
- There is no zero-knowledge masking.
- The code is not constant-time.

## References

- C. Lund, L. Fortnow, H. Karloff, N. Nisan. *Algebraic methods for interactive proof systems.* J. ACM 39(4), 1992.
- S. Goldwasser, Y. Kalai, G. Rothblum. *Delegating computation: interactive proofs for muggles.* STOC 2008.
- J. Thaler. *Time-optimal interactive proofs for circuit evaluation.* CRYPTO 2013.
- T. Xie, J. Zhang, Y. Zhang, C. Papamanthou, D. Song. *Libra: succinct zero-knowledge proofs with optimal prover computation.* CRYPTO 2019.
- E. Ben-Sasson, I. Bentov, Y. Horesh, M. Riabzev. *Fast Reed-Solomon interactive oracle proofs of proximity.* ICALP 2018.
- A. Fiat, A. Shamir. *How to prove yourself.* CRYPTO 1986.
- J. Thaler. *Proofs, Arguments, and Zero-Knowledge.* Foundations and Trends in Privacy and Security, 2022.

---

**Author:** Dr. Kainat Rizwan

# Verifiable Delay Functions: Time-Lock Puzzles, Wesolowski and Pietrzak Proofs over RSA and Class Groups

## Overview

A verifiable delay function (VDF) takes a prescribed number of *sequential* steps to evaluate,
yet anyone can check the result quickly. This project implements the repeated-squaring VDF
`y = x^(2^T)` from scratch, in two groups of unknown order, with both standard proof systems,
two applications and the attacks that motivate the details.

| Module | Contents |
|---|---|
| `numtheory.py` | Miller-Rabin, safe primes, Jacobi symbol, Tonelli-Shanks, Fiat-Shamir hashing |
| `groups.py` | `(Z/NZ)*/{±1}` and imaginary quadratic class groups (reduction, Gauss composition) |
| `proofs.py` | Evaluation, Wesolowski (long-division and bucketed provers), Pietrzak (with checkpoint caching), aggregation |
| `timelock.py` | Rivest-Shamir-Wagner time-lock puzzle with encrypt-then-MAC |
| `attacks.py` | Trapdoor forgery, low-order element attack, weak Fiat-Shamir forgery |
| `beacon.py` | Chained randomness beacon and last-revealer bias simulation |

## How it works

**Delay.** Without knowing the group order, the only known way to compute `x^(2^T)` is `T`
squarings one after another. Someone who knows the order (`phi(N)` for RSA) can reduce `2^T`
first. That shortcut seals a time-lock puzzle cheaply, and also forges proofs.

**Groups.** RSA needs a trusted party to generate `N` and forget its factors. The class group of
discriminant `D = -p` needs only a public seed. Elements are reduced forms `(a, b, c)` with
`b² - 4ac = D`, and choosing `p` prime makes the class number odd.

**Wesolowski.** The challenge is a 128-bit prime `l = H(x, y, T)`. With `2^T = q·l + r`, the
proof is `π = x^q`, and the verifier checks `π^l · x^r = y`. The bucketed prover writes `q` in
base `2^κ` and reuses every `κγ`-th power saved during evaluation.

**Pietrzak.** The prover sends the midpoint `μ = x^(2^(T/2))`. Both parties draw `r`, and the
claim becomes `(x^r·μ)^(2^(T/2)) = μ^r·y`. This repeats until `T = 1`. Odd `T` is handled by
replacing `x` with `x²`. The first few midpoints can be assembled from checkpoints.

**Aggregation.** Many statements with a common `T` are combined with hash-derived 128-bit
exponents and proved with one element.

**Low-order elements.** If `z` has small order `d`, a cheater claims `y·z` and multiplies each
midpoint by `z^k`. The error exponent changes by `k(r - 2^(T/2)) mod d`, and since `r` depends
on `k`, grinding over `k` cancels it. This is why the RSA group is taken modulo `±1`.

## Complexity

`M` is the cost of one group operation, `λ = 128` the challenge length.

| Operation | Time | Space (group elements) |
|---|---|---|
| Evaluation | `T·M` (sequential) | `O(1)` |
| Wesolowski prove, long division | about `1.5·T·M` | `O(1)` |
| Wesolowski prove, bucketed | about `(T/κ + γ·2^(κ+1))·M` | `T/(κγ) + 2^κ` |
| Wesolowski verify / proof size | `O(λ)·M` | 1 element |
| Pietrzak prove, no cache | about `T·M + O(λ log T)·M` | `O(log T)` |
| Pietrzak prove, `s` cached rounds | `O(2^s·s·λ + T/2^s + λ log T)·M` | `2^s + log T` |
| Pietrzak verify / proof size | `O(λ log T)·M` | `log T` elements |

Class group composition and reduction cost `O(n²)` bit operations for an `n`-bit discriminant
with schoolbook arithmetic.

## Usage

```python
import random
from delay_proofs import (ClassGroup, create_puzzle, solve_puzzle,
                          wesolowski_prove, wesolowski_verify)

group = ClassGroup.from_seed(b"public randomness", bits=512)
x = group.hash_to_element(b"block 1024")
y, proof = wesolowski_prove(group, x, 4096, kappa=6, gamma=2)
assert wesolowski_verify(group, x, y, 4096, proof)

puzzle = create_puzzle(b"sealed bid", delay=100_000, bits=1024, rng=random.SystemRandom())
assert solve_puzzle(puzzle) == b"sealed bid"
```

```
python -m pytest -q
python examples/demo.py
```

## Results

One run of `examples/demo.py` (CPython 3.12, single core). Timings vary between machines.
Prover columns include evaluation.

| Group, delay | Scheme | Eval + prove (ms) | Verify (ms) | Proof (bytes) |
|---|---|---|---|---|
| RSA-1024, T = 16384 (eval 51 ms) | Wesolowski | 68 | 2.50 | 128 |
| | Pietrzak | 77 | 18.13 | 1792 |
| Class group 512-bit, T = 2048 (eval 157 ms) | Wesolowski | 190 | 31.05 | 66 |
| | Pietrzak | 558 | 327.35 | 726 |

- The bucketed Wesolowski proof step took 35 ms against 232 ms for long division (6.6x).
- A time-lock puzzle with `T = 100000` was sealed in 1.02 s, mostly key generation, and opened in 0.31 s.
- Checkpoint caching in Pietrzak pays off only for a few rounds at these delays. The exponents
  grow by 128 bits per cached round, so around six rounds or more cost more than they save.
- All four forgeries in the demo are accepted by the deliberately weakened verifiers or setups.

Share of 20000 beacon rounds in which the last participant obtained the desired bit:

| Candidate reveals | Plain hash beacon | Delay beacon |
|---|---|---|
| 2 | 0.744 | 0.499 |
| 4 | 0.938 | 0.499 |
| 8 | 0.996 | 0.499 |

The delay-beacon column models an adversary who cannot finish any evaluation before the deadline.

## Limitations

This is a study implementation and is not constant-time. Parameters are chosen for speed: real
deployments use at least 2048-bit RSA moduli and considerably larger discriminants than 512 bits.
An odd class number rules out elements of order two only. Pietrzak soundness and aggregation
still assume that small odd-order elements are hard to find. Wall-clock delay also depends on
how much faster an adversary's squaring hardware is than the honest evaluator's.

## References

- R. Rivest, A. Shamir, D. Wagner. *Time-lock Puzzles and Timed-release Crypto*. MIT/LCS/TR-684, 1996.
- D. Boneh, J. Bonneau, B. Bünz, B. Fisch. *Verifiable Delay Functions*. CRYPTO 2018.
- B. Wesolowski. *Efficient Verifiable Delay Functions*. EUROCRYPT 2019.
- K. Pietrzak. *Simple Verifiable Delay Functions*. ITCS 2019.
- D. Boneh, B. Bünz, B. Fisch. *A Survey of Two Verifiable Delay Functions*. ePrint 2018/712.
- J. Buchmann, H. C. Williams. *A Key-Exchange System Based on Imaginary Quadratic Fields*. J. Cryptology, 1988.
- H. Cohen. *A Course in Computational Algebraic Number Theory*. Springer, 1993.
- A. K. Lenstra, B. Wesolowski. *A Random Zoo: Sloth, Unicorn, and trx*. ePrint 2015/366.

---

**Author:** Dr. Kainat Rizwan

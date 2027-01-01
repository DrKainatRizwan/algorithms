# Code-Based Cryptography: Goppa McEliece, Niederreiter and Information-Set Decoding

## Overview

McEliece's 1978 cryptosystem is one of the oldest public-key schemes with no known efficient quantum attack. The public key is a scrambled generator (or parity-check) matrix of a binary Goppa code. Without the hidden structure, decryption means decoding a random-looking linear code, which is NP-hard in the worst case.

This project builds the whole chain from field arithmetic upwards, using only NumPy and the standard library:

| Module | Contents |
|---|---|
| `field.py` | GF(2^m) log tables, polynomial arithmetic, partial Euclid, Ben-Or irreducibility test |
| `linalg.py` | Gaussian elimination, null space and inversion over GF(2) |
| `goppa.py` | Binary irreducible Goppa codes and Patterson decoding |
| `schemes.py` | McEliece, Niederreiter, constant-weight encoding, a Niederreiter KEM |
| `isd.py` | Prange, Lee-Brickell and Stern decoding, work-factor estimates |
| `attacks.py` | Malleability, reaction attack, message-resend attack |

This is a study implementation. It is **not constant time** and must not be used to protect data.

## How it works

**Goppa codes.** Choose distinct support elements `L_1..L_n` in GF(2^m) and an irreducible polynomial `g` of degree `t`. The code is the set of binary words with `S(x) = Σ c_i / (x − L_i) ≡ 0 (mod g)`. It has dimension at least `n − mt` and minimum distance at least `2t + 1`.

**Patterson decoding.** For a received word with syndrome `S`:

1. Compute `T = S^-1 mod g`. If `T = x`, the locator is `σ = x`.
2. Take `R = sqrt(T + x) mod g`.
3. Run Euclid on `(g, R)` until `a ≡ bR (mod g)` with `deg a ≤ t/2`.
4. Set `σ(x) = a² + x b²`. Its roots in the support are the error positions.

A result is accepted only if `σ` splits completely over the support and the corrected word has zero syndrome.

**Niederreiter.** The public key is `H = [I | T]` and the plaintext is a weight-`t` vector `e`, sent as `s = He`. The word `(s, 0)` has syndrome `s`, so decoding it returns `e`. The KEM adds a confirmation hash and implicit rejection.

**Information-set decoding.** Each iteration picks a random information set and reduces `[H | s]`.

- *Prange* hopes that all errors lie outside the information set.
- *Lee-Brickell* allows `p` errors inside it and enumerates them.
- *Stern* splits the set into two random halves with `p` errors each and finds collisions on an `l`-bit window.

## Complexity

| Operation | Time | Space |
|---|---|---|
| Key generation | O((mt)² n) elimination, plus expected about t irreducibility tests | O(mtn) |
| Encapsulation | O(mtn) | O(mtn) |
| Patterson decoding | O(nt + t²) | O(n + t) |
| Prange iteration | O((n−k)² n) | O(n(n−k)) |
| Stern iteration | O((n−k)² n + L·p + L²/2^l · (n−k)), L = C(k/2, p) | O(L) |

The number of ISD iterations is the inverse of the per-iteration success probability, for example `C(n,t) / C(n−k,t)` for Prange.

## Usage

```python
import numpy as np
from goppa_mceliece import NiederreiterKEM, stern, work_factor

rng = np.random.default_rng(1)
kem = NiederreiterKEM(m=9, t=20, rng=rng)
ciphertext, key = kem.encapsulate(rng)
assert kem.decapsulate(ciphertext) == key

print(work_factor(3488, 2720, 64, "stern"))   # about 150
```

Run the tests and demo:

```bash
python -m pytest -q
python examples/demo.py
```

## Results

From `examples/demo.py` (timings depend on the machine).

| n | k | t | Public key | Key generation | Encapsulation | Decapsulation |
|---|---|---|---|---|---|---|
| 256 | 176 | 10 | 1.7 KiB | 0.03 s | 0.2 ms | 1.0 ms |
| 512 | 332 | 20 | 7.3 KiB | 0.05 s | 0.6 ms | 1.2 ms |
| 1024 | 624 | 40 | 30.5 KiB | 0.19 s | 2.0 ms | 2.6 ms |

Information-set decoding on random [120, 60] codes with weight 7, averaged over 10 instances:

| Algorithm | Mean iterations | Theory | Mean time |
|---|---|---|---|
| Prange | 156.9 | 154.0 | 129.7 ms |
| Lee-Brickell (p=2) | 5.0 | 6.2 | 5.4 ms |
| Stern (p=2, l=8) | 13.3 | 14.2 | 14.8 ms |

Stern needs more iterations than Lee-Brickell here because it fixes four errors in the information set rather than two. Its advantage grows with the code length.

Estimated attack cost in log2 bit operations (memory access not charged):

| Parameters [n, k, t] | Prange | Lee-Brickell | Stern |
|---|---|---|---|
| [1024, 524, 50] | 80.5 | 70.5 | 65.8 |
| [3488, 2720, 64] | 172.7 | 159.8 | 150.1 |
| [6960, 5413, 119] | 296.4 | 281.7 | 270.3 |

Attacks on textbook McEliece with n = 512, t = 18:

- **Reaction attack:** 512 success/failure queries recover the full error vector (0.48 s).
- **Message resend:** two encryptions of one message reveal it, here from the first information set (0.04 s).
- **Malleability:** adding rows of the public key to a ciphertext flips chosen plaintext bits.

These are why practical designs wrap the one-way function in a chosen-ciphertext-secure KEM.

## References

- R. J. McEliece, "A public-key cryptosystem based on algebraic coding theory", DSN Progress Report 42-44, 1978.
- V. D. Goppa, "A new class of linear error-correcting codes", *Probl. Peredachi Inf.*, 1970.
- N. J. Patterson, "The algebraic decoding of Goppa codes", *IEEE Trans. Inf. Theory*, 1975.
- H. Niederreiter, "Knapsack-type cryptosystems and algebraic coding theory", 1986.
- E. Prange, "The use of information sets in decoding cyclic codes", *IRE Trans.*, 1962.
- P. J. Lee and E. F. Brickell, "An observation on the security of McEliece's public-key cryptosystem", EUROCRYPT 1988.
- J. Stern, "A method for finding codewords of small weight", 1989.
- T. Berson, "Failure of the McEliece public-key cryptosystem under message-resend and related-message attack", CRYPTO 1997.
- C. Hall, I. Goldberg and B. Schneier, "Reaction attacks against several public-key cryptosystems", ICICS 1999.
- D. J. Bernstein et al., *Classic McEliece* specification, NIST PQC submission.

---

**Author:** Dr. Kainat Rizwan

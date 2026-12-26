# Leveled Homomorphic Encryption: BFV and CKKS from Scratch

Compute on encrypted data using only the Python standard library and NumPy.
The package implements the two most widely used arithmetic schemes: **BFV**
(exact integers modulo `t`) and **CKKS** (approximate real and complex numbers),
with SIMD slots, ciphertext multiplication, relinearisation, slot rotations,
noise-budget tracking and a demonstration of the CKKS decryption-sharing attack.

> **Not for protecting data.** At `N = 2048` with a modulus of 120 bits or more,
> the parameters are far above the bound (about 54 bits) that the Homomorphic
> Encryption Standard gives for 128-bit security. Randomness comes from NumPy's
> non-cryptographic generator and nothing is constant-time.

## Layout

| Module | Contents |
|--------|----------|
| `ring.py` | NTT-friendly primes, vectorised negacyclic NTT, RNS arithmetic, CRT, automorphisms |
| `keys.py` | Noise sampling, key generation, hybrid key switching with a special prime |
| `bfv.py` | Batching, encryption, add / multiply / rotate, noise budget |
| `ckks.py` | Canonical embedding, rescaling, scale and level management, rotations |
| `circuits.py` | Slot sums, encrypted matrix-vector product, polynomial evaluation |
| `attacks.py` | Secret-key recovery from shared decryptions, noise flooding |

## How it works

**The ring.** All objects live in `R_Q = Z_Q[X]/(X^N + 1)`, with `Q` a product of
primes `q_i = 1 (mod 2N)` below 2^31. A polynomial is an `L x N` integer matrix
of residues, and multiplication is an element-wise product in the NTT domain.

**Encryption.** With a ternary secret `s` and public key `(-(a s + e), a)`, a
ciphertext `(c0, c1)` satisfies `c0 + c1 s = encoded message + small noise`.

**BFV** places the message in the high bits, `round(Q m / t)`. Decryption
computes `round(t (c0 + c1 s) / Q) mod t`. Multiplication takes the tensor
product over the integers (in a wider prime basis) and scales it by `t/Q`. The
noise budget is `log2 Q - log2 |[t (c0 + c1 s)]_Q| - 1`.

**CKKS** encodes `N/2` complex values through the canonical embedding, multiplied
by a scale `Delta`. A product has scale `Delta^2`; *rescaling* divides by the
last prime, so choosing primes close to `Delta` keeps the scale stable. Noise is
treated as part of the approximation error.

**Key switching.** A product has a third component tied to `s^2`, and a rotation
`X -> X^g` produces one tied to `s(X^g)`. Both are converted back to `s` using an
encryption of `P * e_i * s'` for each limb, followed by division by the special
prime `P`, which shrinks the added noise by a factor of `P`.

**Slots and rotations.** Slot `j` is the value of the polynomial at the root
`psi^(3^j)`. The map `X -> X^3` therefore rotates the slots by one position, and
`X -> X^-1` swaps the two BFV rows (or conjugates CKKS slots).

**The attack.** Decrypting a CKKS ciphertext reveals `m' = c0 + c1 s` with the
noise included. Anyone holding the ciphertext and `m'` can solve
`s = (m' - c0) / c1` (Li and Micciancio). Adding fresh Gaussian noise before
release stops this exact solve. The demo widths show the precision trade-off
only; a provable defence needs noise calibrated to the security level.

## Complexity

`N` is the ring degree and `L` the number of primes.

| Operation | Time | Space |
|-----------|------|-------|
| NTT / inverse | `O(L N log N)` | `O(L N)` |
| Encrypt, decrypt, plaintext product | `O(L N log N)` plus CRT for BFV | `O(L N)` |
| Homomorphic addition | `O(L N)` | `O(L N)` |
| Key switch (relinearise, rotate) | `O(L^2 N log N)` | key: `O(L^2 N)` |
| BFV multiply | `O(L N log N)` NTTs plus `O(L^2 N)` big-integer CRT work | `O(L N)` |
| Slot sum over width `w` | `log2 w` key switches | `log2 w` keys |
| `d x d` matrix-vector product | `d` plaintext products, `d - 1` rotations | `d - 1` keys |

## Usage

```python
import numpy as np
from leveled_he import BFV, CKKS, encrypted_polyval

bfv = BFV(seed=1)
bfv.make_galois_keys([1])
ct = bfv.encrypt([3, 1, 4, 1, 5])
bfv.decrypt(bfv.multiply(ct, ct))[:5]      # [ 9  1 16  1 25]
bfv.decrypt(bfv.rotate(ct, 1))[:4]         # [1 4 1 5]
bfv.noise_budget(ct)                       # bits of head-room remaining

ckks = CKKS(seed=2)
x = ckks.encrypt(np.array([-1.0, 0.0, 2.0]))
y = encrypted_polyval(ckks, [0.5, 0.197, 0.0, -0.004], x)   # sigmoid fit
ckks.decrypt(y).real[:3]                   # ~ [0.307, 0.500, 0.862]
```

Rotations need a key for each step used (`make_galois_keys`). CKKS additions
require equal scales; `match_scale` repairs a mismatch at the cost of one level.

```bash
python -m pytest -q
python examples/demo.py
```

## Results

From `examples/demo.py`, `N = 2048`, single CPU core. Timings vary by machine.

**BFV** (`t = 65537`, `log2 Q = 120`): encrypt 7.9 ms, decrypt 4.6 ms, add
0.07 ms, private sum of 1024 values 100 ms (exact).

| Multiplicative depth | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Noise budget (bits) | 94 | 68 | 41 | 15 | 0 |
| Correct | yes | yes | yes | yes | **no** |

Each multiplication costs about 26 bits and 53 ms.

**CKKS** (`Delta = 2^26`, 5 primes, 1024 slots):

| Value | fresh | x^2 | x^4 | x^8 | x^16 |
|---|---|---|---|---|---|
| Max slot error | 2.5e-4 | 3.7e-4 | 7.3e-4 | 1.4e-3 | 2.7e-3 |

An encrypted 16x16 linear layer followed by a cubic sigmoid took 0.36 s, with
maximum error 5.8e-5 against the plaintext computation.

| Release policy | Key recovered | Max error |
|---|---|---|
| Exact decryption | **yes** | 2.2e-4 |
| Flooding, sigma = 2^4 | no | 2.3e-4 |
| Flooding, sigma = 2^10 | no | 1.9e-3 |
| Flooding, sigma = 2^16 | no | 1.2e-1 |

## References

- Z. Brakerski. *Fully homomorphic encryption without modulus switching from classical GapSVP.* CRYPTO 2012.
- J. Fan, F. Vercauteren. *Somewhat practical fully homomorphic encryption.* IACR ePrint 2012/144.
- J. H. Cheon, A. Kim, M. Kim, Y. Song. *Homomorphic encryption for arithmetic of approximate numbers.* ASIACRYPT 2017.
- J. H. Cheon, K. Han, A. Kim, M. Kim, Y. Song. *A full RNS variant of approximate homomorphic encryption.* SAC 2018.
- C. Gentry, S. Halevi, N. Smart. *Homomorphic evaluation of the AES circuit.* CRYPTO 2012.
- S. Halevi, V. Shoup. *Algorithms in HElib.* CRYPTO 2014.
- P. Longa, M. Naehrig. *Speeding up the number theoretic transform.* CANS 2016.
- B. Li, D. Micciancio. *On the security of homomorphic encryption on approximate numbers.* EUROCRYPT 2021.
- M. Albrecht et al. *Homomorphic Encryption Standard.* 2018.

---

**Author:** Dr. Kainat Rizwan

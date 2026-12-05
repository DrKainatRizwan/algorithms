# Verifiable Secret Sharing, Pedersen Commitments and RSA Accumulators

From-scratch implementations of commitment and verifiability primitives in pure Python (standard library only):

- **Pedersen commitments** (scalar and vector), homomorphic addition, a Fiat-Shamir proof of knowledge of an opening, and trapdoor equivocation (demonstrating perfect hiding).
- **Feldman VSS** and **Pedersen VSS** over a prime-order Schnorr group, with share verification and Lagrange reconstruction.
- **Joint-Feldman DKG** with complaint handling: dealers who hand out inconsistent shares are disqualified.
- **RSA accumulator** with membership and non-membership (Bezout) witnesses and holder-side witness updates on additions and deletions.

## How it works

**Group.** `p = 2q + 1` is a safe prime, and the group is the order-`q` subgroup of quadratic residues. Generators `g` and `h` are obtained by hashing and squaring, so `log_g h` is unknown, which is what makes Pedersen binding.

**Pedersen commitment.** `C = g^m h^r`. It is perfectly hiding (any `C` opens to any `m` given the trapdoor) and binding under the discrete-log assumption. `C1 * C2` commits to `m1 + m2`.

**Feldman VSS.** The dealer picks `f(x) = a_0 + ... + a_{t-1} x^{t-1}`, gives `f(i)` to party `i`, and publishes `A_j = g^{a_j}`. Party `i` checks `g^{f(i)} = prod_j A_j^{i^j}`. Hiding is computational, since `A_0 = g^secret` is public.

**Pedersen VSS.** Two polynomials `f, f'` are used, with `C_j = g^{a_j} h^{b_j}` and the check `g^{f(i)} h^{f'(i)} = prod_j C_j^{i^j}`. Hiding is information-theoretic.

**DKG.** Each party deals a Feldman VSS of a random value. Parties whose shares fail verification are disqualified. The final key is the sum over qualified dealers, and no party ever sees it.

**Accumulator.** Elements are hashed to primes `x_i`, and `A = g^{prod x_i} mod N`. The membership witness is `w = g^{prod_{j != i} x_j}` and is checked by `w^{x_i} = A`. For non-membership, Bezout gives `a*u + b*x = 1` with `u = prod x_i`, the witness is `(a, g^b)`, and it is checked by `A^a * d^x = g`. When another element `y` is deleted, a holder of `w` for `x` computes `w' = w^b A'^a` with `a x + b y = 1`.

## Complexity

| Operation | Time | Space |
|---|---|---|
| Deal (Feldman/Pedersen), n parties, threshold t | O(n t) mults + O(t) exps | O(n + t) |
| Verify one share | O(t) modular exponentiations | O(t) |
| Reconstruct | O(t^2) | O(t) |
| Pedersen commit/open | 2 exponentiations | O(1) |
| Accumulator add | 1 exponentiation | O(1) |
| Membership witness (from scratch) | O(k) exponent size | O(k) |
| Witness verify / update | 1 exponentiation | O(1) |

## Usage

```python
import random
from vss_commitments import SchnorrGroup, Feldman, Pedersen, RSAAccumulator

G = SchnorrGroup.generate(128, seed=5)
rng = random.Random(0)

vss = Feldman(G, t=4, n=9)
deal = vss.deal(424242, rng)
assert all(vss.verify_share(s, deal.commitments) for s in deal.shares)
assert vss.reconstruct(deal.shares[4:]) == 424242

acc = RSAAccumulator(512, seed=1)
acc.add(b"alice")
w = acc.membership_witness(b"alice")
assert acc.verify_membership(b"alice", w)
```

Run `python examples/demo.py` for a walkthrough and `python -m pytest -q` for the tests.

## Results

Demo output (128-bit group, 512-bit RSA modulus):

```
Group: 128-bit safe prime, valid=True
Homomorphic sum opens to 123: True
Feldman VSS (t=4,n=9): 9/9 shares verify, recovered=424242
  tampered share accepted: False
Pedersen VSS (t=4,n=9): 9/9 shares verify, recovered=424242
  tampered share accepted: False
DKG: disqualified=[3], key consistent=True
Membership of user7: True
Non-membership of mallory: True
Witness survives deletion of user20: True
```

Timings (128-bit group, single core, t = n/2 + 1):

| n | Feldman deal | Feldman verify all | Pedersen deal | Pedersen verify all |
|---|---|---|---|---|
| 10 | 0.2 ms | 0.5 ms | 0.4 ms | 0.8 ms |
| 50 | 1.1 ms | 21.6 ms | 2.2 ms | 23.2 ms |
| 100 | 2.5 ms | 133.2 ms | 5.1 ms | 137.3 ms |

Accumulator (512-bit modulus): 50 insertions take 17 ms and 200 take 68 ms. Witness generation from scratch takes 3.6 ms for 50 elements and 14.7 ms for 200. Verification is constant at about 0.3 ms.

The parameter sizes are for demonstration and are far too small for real security.

## References

- T. P. Pedersen, "Non-Interactive and Information-Theoretic Secure Verifiable Secret Sharing", CRYPTO 1991.
- P. Feldman, "A Practical Scheme for Non-interactive Verifiable Secret Sharing", FOCS 1987.
- A. Shamir, "How to Share a Secret", CACM 1979.
- R. Gennaro, S. Jarecki, H. Krawczyk, T. Rabin, "Secure Distributed Key Generation for Discrete-Log Based Cryptosystems", EUROCRYPT 1999.
- J. Benaloh, M. de Mare, "One-Way Accumulators", EUROCRYPT 1993.
- J. Camenisch, A. Lysyanskaya, "Dynamic Accumulators and Application to Efficient Revocation of Anonymous Credentials", CRYPTO 2002.
- J. Li, N. Li, R. Xue, "Universal Accumulators with Efficient Nonmembership Proofs", ACNS 2007.

---

**Author:** Dr. Kainat Rizwan

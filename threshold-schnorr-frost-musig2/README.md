# Threshold and Multi-Party Schnorr Signatures: FROST, ROAST, MuSig2 and the Attacks They Prevent

## Overview

A signing key held in one place is a single point of failure. This project splits
that responsibility over secp256k1, using only the Python standard library:

- **FROST** t-of-n threshold signatures, with identification of cheating signers
- **ROAST**, a coordinator that makes FROST finish despite faulty or silent signers
- **MuSig2** n-of-n multi-signatures with key aggregation
- **Distributed key generation**, proactive share refresh and lost-share repair
- **Attacks** on naive designs: rogue keys, nonce reuse and the ROS forgery

All signing protocols output a standard 64-byte BIP-340 signature, so a verifier
cannot tell how many parties took part.

> The arithmetic is not constant-time and there is no transport security. This is
> a study implementation, not a wallet. The FROST and MuSig2 encodings are not
> wire-compatible with RFC 9591 or BIP-327.

## Layout

| Module | Contents |
|--------|----------|
| `threshold_sig/curve.py` | Jacobian arithmetic, Pippenger multi-scalar multiplication, BIP-340, batch verification |
| `threshold_sig/sharing.py` | Shamir and Feldman sharing, DKG, refresh, repair |
| `threshold_sig/frost.py` | Two-round threshold signing and share verification |
| `threshold_sig/roast.py` | Asynchronous robust coordinator (simulated network) |
| `threshold_sig/musig2.py` | Key aggregation, two-nonce signing, partial verification |
| `threshold_sig/attacks.py` | Vulnerable co-signer and the attacks against it |

## How it works

**Key generation.** Each participant `i` samples a polynomial `f_i` of degree
`t-1`, publishes commitments `a_k·G` with a proof of knowledge of `a_0`, and sends
`f_i(j)` to participant `j`. Dealers with a bad proof or share are excluded.
Participant `j` holds `x_j = Σ f_i(j)`; the group key is `Y = Σ a_{i,0}·G`, and no
one ever sees `x = f(0)`.

**FROST.** Round one publishes `(D_i, E_i) = (d_i·G, e_i·G)`. Round two derives a
binding factor `ρ_i = H(Y, m, B, i)` over the whole commitment list `B`, sets
`R = Σ (D_i + ρ_i·E_i)` and `c = H(R, Y, m)`, and returns
`z_i = d_i + ρ_i·e_i + c·λ_i·x_i`, where `λ_i` is the Lagrange coefficient. The
sum of the `z_i` is a Schnorr signature. BIP-340 requires even-y points, so
nonces and shares are negated as needed. Each `z_i` can be checked on its own,
which names the culprit when aggregation fails.

**ROAST.** A session starts whenever `t` signers are idle, and a signer becomes
idle only after returning a valid share. Each faulty signer can therefore stall at
most one session, so at most `n-t+1` sessions are needed when `t` signers are
honest.

**MuSig2.** Keys are aggregated as `Q = Σ H(L, X_i)·X_i`, which blocks rogue
keys. Each signer sends two nonces, combined with `b = H(R_1, R_2, Q, m)`.

**ROS forgery.** A naive signer answers `s = r + c·x` for any final nonce. With
`l = 256` sessions open, the attacker prepares two challenges `c_i^0, c_i^1` per
session and weights them by `ρ_i = 2^i / (c_i^1 - c_i^0)`. The forged nonce
`R* = Σ ρ_i·R_i` is fixed before any choice is made, so the attacker can compute
`c* = H(R*, P, m*)` and then spell it in binary by picking which challenge each
session receives. In FROST and MuSig2 the effective nonce depends on a hash of
what is being signed, so `R*` cannot be fixed in advance.

## Complexity

`t` signers, `n` participants, `k` points; costs counted in scalar
multiplications (SM, about 256 doublings each).

| Operation | Time | Communication / space |
|-----------|------|-----------------------|
| DKG (all parties simulated in one process) | O(n² t) SM | O(n²) shares, O(nt) commitments |
| FROST signing, per signer | O(t) SM + O(t²) field ops | 2 points + 1 scalar |
| FROST share verification | O(1) SM + O(t) field ops | - |
| ROAST | at most n-t+1 FROST sessions | O(t(n-t+1)) messages |
| MuSig2 key aggregation / signing | O(n) SM | 2 points + 1 scalar |
| Multi-scalar multiplication (Pippenger) | O(256·k / log k) additions | O(k / log k) buckets |
| ROS attack | O(l) SM, l = 256 sessions | O(l) |

Signing and verification costs depend on `t`, not on `n`.

## Usage

```python
import threshold_sig as ts

packages, disqualified = ts.run_dkg(t=3, n=5)
signature = ts.sign_with_quorum(packages, [1, 3, 5], b"release v2.0")
assert ts.verify(packages[1].group_key.xonly(), b"release v2.0", signature)
```

Running the two rounds explicitly:

```python
from threshold_sig import frost

signers = [ts.FrostSigner(packages[i]) for i in (2, 3, 4)]
commitments = [s.commit() for s in signers]
shares = {s.identifier: s.sign(b"msg", commitments) for s in signers}
context = frost.signing_context(packages[1].group_key, b"msg", commitments)
signature = ts.aggregate(context, shares, packages[1].verification_shares)
```

```bash
python -m pytest -q      # 22 tests, including BIP-340 test vector 0
python examples/demo.py
```

## Results

From `examples/demo.py` (CPython 3.12, one core; timings vary by machine). The
times cover all parties run one after another in a single process.

| t-of-n | DKG (ms) | FROST sign (ms) |
|--------|----------|-----------------|
| 2-3 | 12.4 | 11.1 |
| 3-5 | 31.2 | 18.7 |
| 7-10 | 131.5 | 70.2 |
| 11-15 | 363.2 | 151.0 |

| MuSig2 signers | Full protocol (ms) |
|----------------|--------------------|
| 2 | 7.6 |
| 8 | 25.2 |
| 32 | 92.2 |

**ROAST**, 5-of-12 with 7 faulty signers over 20 runs: a mean of 4.40 sessions
with silent signers and 4.45 with invalid shares, worst case 6 (bound 8).

**Batch verification:** 128 signatures took 79.4 ms in one batch against 195.5 ms
one by one (2.5x). At 16 signatures the gain was 1.7x.

**Attacks:** a deterministic nonce gave up the co-signer's key after two
sessions. The ROS forgery failed with 128 concurrent sessions and succeeded with
256 in 275 ms. Limiting concurrency below the bit length of the group order
stops this particular solver, but not subexponential Wagner-style variants, so
binding factors are the proper fix.

## References

- C. P. Schnorr, *Efficient signature generation by smart cards*, J. Cryptology, 1991.
- A. Shamir, *How to share a secret*, CACM, 1979.
- P. Feldman, *A practical scheme for non-interactive verifiable secret sharing*, FOCS 1987.
- T. Pedersen, *A threshold cryptosystem without a trusted party*, EUROCRYPT 1991.
- R. Gennaro, S. Jarecki, H. Krawczyk, T. Rabin, *Secure distributed key generation for discrete-log based cryptosystems*, EUROCRYPT 1999. (Shows that Pedersen-style DKG, as used here, lets an adversary bias the public key.)
- C. Komlo, I. Goldberg, *FROST: Flexible round-optimized Schnorr threshold signatures*, SAC 2020; RFC 9591.
- T. Ruffing, V. Ronge, E. Jin, J. Schneider-Bensch, D. Schröder, *ROAST: Robust asynchronous Schnorr threshold signatures*, CCS 2022.
- J. Nick, T. Ruffing, Y. Seurin, *MuSig2: Simple two-round Schnorr multi-signatures*, CRYPTO 2021.
- M. Drijvers et al., *On the security of two-round multi-signatures*, IEEE S&P 2019.
- F. Benhamouda, T. Lepoint, J. Loss, M. Orrù, M. Raykova, *On the (in)security of ROS*, EUROCRYPT 2021.
- P. Wuille, J. Nick, T. Ruffing, *BIP-340: Schnorr signatures for secp256k1*.

---

**Author:** Dr. Kainat Rizwan

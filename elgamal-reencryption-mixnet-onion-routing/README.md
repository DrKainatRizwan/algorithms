# ElGamal Re-encryption Mixnet with Verifiable Shuffles and Onion Routing

## Overview
A from-scratch toolkit for anonymous communication, using only the standard library and NumPy. It contains:

- ElGamal over the quadratic-residue subgroup of a safe prime, with re-encryption, homomorphic product and distributed decryption with Chaum–Pedersen proofs.
- A re-encryption mixnet whose shuffles carry a cut-and-choose (Sako–Kilian style, Fiat–Shamir) proof of correctness.
- Layered onion encryption (hybrid ElGamal, hash-based stream cipher, HMAC) with batching, shuffling, replay-protected mix nodes.
- Anonymity analysis: a Bayesian timing-correlation attack on a stop-and-go mix and cascade entropy with corrupt mixes.

Group parameters are small (256-bit) for speed; this is educational code, not production cryptography.

## How it works
1. **Re-encryption.** `(a, b) -> (a·g^t, b·h^t)` keeps the plaintext but makes the ciphertext unlinkable to the original.
2. **Shuffle.** A server picks a permutation π and randomness r, and outputs `out[i] = ReEnc(in[π(i)]; r[i])`.
3. **Proof.** For each round the server commits to an intermediate shuffle M of the input. A hash-derived bit asks it to open either input→M or M→output (composition permutation `σ⁻¹∘π`, randomness `r - s`). A cheater survives each round with probability 1/2.
4. **Distributed decryption.** Each mix server holds `x_i`; the joint key is `∏ g^{x_i}`. Servers publish `a^{x_i}` with a Chaum–Pedersen proof and the plaintext is `b / ∏ a^{x_i}`.
5. **Onion routing.** The sender wraps the message once per hop; each node peels one layer, and a threshold mix shuffles the batch before flushing.
6. **Timing attack.** With exponential delays, the posterior of input *i* for output *j* is proportional to the delay density at `t_j - t_i`.

## Complexity
- Shuffle of n ciphertexts with k rounds: O((k+1)·n) modular exponentiations, O(k·n) space for the proof. Verification: O(k·n).
- Onion build/peel: O(L) public-key operations for L hops.
- Timing attack: O(n²) time and memory.

## Usage
```python
import random
from mixnet_toolkit import Group, keygen, encrypt, shuffle, verify_shuffle, decrypt

G, rng = Group.default(), random.Random(1)
kp = keygen(G, rng)
cts = [encrypt(G, kp.h, m, rng) for m in range(1, 9)]
out, proof = shuffle(G, kp.h, cts, rng, rounds=16)
assert verify_shuffle(G, kp.h, cts, out, proof)
print(sorted(decrypt(kp, c) for c in out))
```

## Results
From `python examples/demo.py` (runs in under a second):

- 3 proven shuffles of 10 ballots (16 rounds each): 0.12 s, transcript valid; a forged output is rejected.
- Timing attack on a stop-and-go mix (rate 1, n = 400):

| Mean delay | Top-1 linking accuracy | Posterior entropy (bits) |
|-----------:|-----------------------:|-------------------------:|
| 0.05 | 0.943 | 0.17 |
| 0.50 | 0.698 | 1.11 |
| 2.00 | 0.333 | 2.57 |
| 10.00 | 0.065 | 4.71 |
| 50.00 | 0.022 | 6.79 |

- Cascade of 4 mixes, 16 messages: 4.00 bits (log2 16) as long as one mix is honest, 0 bits when all are corrupt.

Run the tests with `python -m pytest -q` (19 tests).

## References
- D. Chaum, "Untraceable electronic mail, return addresses, and digital pseudonyms", CACM 1981.
- K. Sako, J. Kilian, "Receipt-free mix-type voting scheme", EUROCRYPT 1995.
- D. Chaum, T. Pedersen, "Wallet databases with observers", CRYPTO 1992.
- T. ElGamal, "A public key cryptosystem and a signature scheme based on discrete logarithms", 1985.
- D. Goldschlag, M. Reed, P. Syverson, "Onion routing", CACM 1999.
- D. Kesdogan, J. Egner, R. Büschkes, "Stop-and-go MIXes", IH 1998.

---

**Author:** Dr. Kainat Rizwan

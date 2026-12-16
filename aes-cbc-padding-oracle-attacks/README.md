# AES, Block-Cipher Modes and Padding-Oracle Attacks

## Overview
A from-scratch AES (128/192/256) with ECB, CBC, CTR and GCM modes, plus a collection of
practical attacks against *misused* modes, each run against a simulated vulnerable service:

- **CBC padding oracle** (Vaudenay 2002): full plaintext decryption and chosen-plaintext forgery, using only a "padding valid?" bit, including a noisy timing-channel variant.
- **ECB byte-at-a-time** secret recovery, with automatic block-size, mode and unknown-prefix-length detection.
- **CBC bit flipping** to forge an `admin=true` cookie.
- **CTR keystream reuse**: via a seekable-edit API and via statistical (per-column, English-scored) recovery from many ciphertexts.
- **CBC-MAC** extension forgery on raw, unprefixed CBC-MAC.

Standard-library only; AES is validated against FIPS 197, SP 800-38A and NIST GCM vectors.

## How it works
**Padding oracle.** In CBC, `P_i = D(C_i) xor C_{i-1}`. Submitting a forged previous block `F` with a target block `C`, the server accepts when `D(C) xor F` ends in valid PKCS#7 padding. Searching the last byte of `F` for acceptance reveals `D(C)[15]` (`= g xor 0x01`); setting that byte so the padding is `0x02` and repeating reveals the next byte, and so on. A neighbour-byte perturbation rules out accidental `02 02` padding on the first byte. Real plaintext is `D(C) xor C_{i-1}`. Running the procedure backwards from a random final block lets the attacker *encrypt* any message.

**ECB.** Equal plaintext blocks give equal ciphertext blocks, so aligning one unknown byte at the end of a block and testing 256 guesses recovers the secret one byte at a time.

**Bit flipping.** Flipping bit `j` of `C_{i-1}` flips bit `j` of `P_i` (at the cost of garbling `P_{i-1}`).

**CTR reuse.** Reusing a nonce reuses the keystream, reducing to a many-time pad: each column is a single-byte XOR cipher solved by scoring candidate plaintexts.

**CBC-MAC.** With `T1 = MAC(m1)` and `T2 = MAC(m2)`, the MAC of `m1 || (m2[0] xor T1) || m2[1:]` equals `T2`.

## Complexity
| Attack | Queries | Space |
|---|---|---|
| Padding-oracle decrypt, n blocks | ≤ 256·16·n (≈128·16·n on average) | O(n) |
| Padding-oracle forge, n blocks | same, plus one block | O(n) |
| ECB byte-at-a-time, secret length L | ≤ 256·L | O(L) |
| CTR column recovery, k texts of length m | 256·k·m scoring ops | O(m) |
| Bit flip / MAC forgery | O(1) | O(1) |

## Usage
```python
from cipher_attacks import PaddingOracle, padding_oracle_decrypt
from cipher_attacks.modes import pkcs7_unpad

key, iv = bytes(range(16)), bytes(16)
oracle = PaddingOracle(key)
ct = oracle.encrypt(iv, b"attack at dawn")
print(pkcs7_unpad(padding_oracle_decrypt(oracle.valid, iv, ct)))
```
Run `python examples/demo.py` for all attacks and `python -m pytest -q` for the tests (20 tests).

## Results (from `examples/demo.py`)
| Experiment | Result |
|---|---|
| Padding oracle, 1 block | recovered, 1522 queries (95 / byte) |
| Padding oracle, 3 blocks | recovered, 5398 queries (112 / byte) |
| Padding oracle, 6 blocks | recovered, 10852 queries (113 / byte) |
| Forge 16-byte chosen plaintext | accepted, 4804 queries |
| Timing oracle (noise σ=3, gap 30, 3 samples) | recovered, 2133 timed queries |
| ECB byte-at-a-time (34-byte secret, 4-byte prefix) | recovered, 3907 queries |
| CBC bit flip, CBC-MAC forgery, CTR edit leak | all succeed |
| CTR many-time pad (10 texts) | ~97% of bytes recovered |

The padding oracle averages roughly 112 queries per byte, close to the 128 expected for a uniform search.

## References
- S. Vaudenay, "Security Flaws Induced by CBC Padding", EUROCRYPT 2002.
- J. Daemen, V. Rijmen, *The Design of Rijndael*, Springer, 2002; NIST FIPS 197.
- NIST SP 800-38A and SP 800-38D (CBC/CTR and GCM).
- M. Bellare, J. Kilian, P. Rogaway, "The Security of the Cipher Block Chaining Message Authentication Code", JCSS 2000.
- N. Mavrogiannopoulos et al., "A Cross-Protocol Attack on the TLS Protocol", CCS 2012.

---

**Author:** Dr. Kainat Rizwan

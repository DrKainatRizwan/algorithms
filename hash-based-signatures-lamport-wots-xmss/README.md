# Hash-Based Signatures: Lamport, Winternitz, Merkle (XMSS-style) and Hypertrees

## Overview
Post-quantum digital signatures whose security rests only on the preimage and collision resistance of a hash function. This project implements, from scratch on top of SHA-256:

- **Lamport** one-time signatures, with a key-reuse forgery demonstration.
- **WOTS+-style Winternitz** signatures with keyed chains, a checksum and parameter `w` in {4, 16, 256}.
- **Merkle trees** with position-bound node hashing and authentication paths.
- A **stateful Merkle signature scheme** (many-time, XMSS-like) with explicit key exhaustion.
- A **hypertree** (XMSS^MT-style) that certifies lower-tree roots with upper-tree signatures, using lazily built trees.

## How it works
1. **Lamport.** The secret key is 2x256 random strings; the public key is their hashes. To sign a 256-bit digest, reveal secret `sk[b_i][i]` for each bit `b_i`. A second signature exposes more secrets, so a key must be used once.
2. **Winternitz.** Each digit `d` in base `w` is signed by revealing the `d`-th element of a hash chain of length `w-1`. The verifier hashes the remaining `w-1-d` steps to reach the chain top. A checksum `sum(w-1-d_i)` is signed as extra digits: advancing any message chain lowers the checksum, which cannot be done without inverting the hash.
3. **Merkle scheme.** `2^h` WOTS public keys become leaves of a tree. The root is the public key; a signature is `(leaf index, WOTS signature, authentication path)`. The signer keeps the next index as state and refuses to sign after exhaustion.
4. **Hypertree.** `d` layers of height `h` give `2^(d*h)` signatures. Layer `l` signs the root of the layer `l-1` tree used below it; the verifier chains the implied roots up to the public root. Only trees on the used path are generated.

## Complexity
Let `n`=32 bytes, `len` = number of WOTS chains.

| Operation | Time (hashes) | Space |
|-----------|---------------|-------|
| Lamport sign / verify | O(256) / O(256) | signature 256n |
| WOTS keygen / sign / verify | len(w-1) / <= len(w-1) / <= len(w-1) | len*n |
| MSS keygen (height h) | 2^h len (w-1) | 2^(h+1) n tree |
| MSS sign / verify | O(1) after keygen / len(w-1) + h | (len+h) n |
| Hypertree keygen | one tree of height h | d trees live |
| Hypertree signature | d trees' leaf signing | d (len+h) n |

## Usage
```python
from hash_signatures import MerkleSigner, HyperTreeSigner, mss, hypertree

signer = MerkleSigner(b"\x01" * 32, height=4, w=16)
sig = signer.sign(b"hello")
assert mss.verify(signer.public_key, b"hello", sig)

ht = HyperTreeSigner(b"\x02" * 32, layers=2, height=3)
hs = ht.sign(b"hello")
assert hypertree.verify(ht.public_key, b"hello", hs, 2, 3)
```

Run `python examples/demo.py` for the demo and `python -m pytest -q` for the tests (20 tests).

## Results (from `examples/demo.py`)
| Winternitz w | chains | signature bytes | keygen ms | sign ms | verify ms |
|---|---|---|---|---|---|
| 4 | 133 | 4256 | 0.8 | 0.6 | 0.4 |
| 16 | 67 | 2144 | 1.6 | 0.9 | 0.8 |
| 256 | 34 | 1088 | 12.3 | 6.8 | 6.0 |

- Lamport signature: 8192 B, public key 16384 B.
- Key reuse: after 8 reused signatures a random message is forgeable with probability 0.37; after 12, 0.94. The demo forged a new message from 14 reused signatures.
- Merkle scheme (h=4, w=16): 16 signatures, 2276 B each, keygen 30 ms.
- Hypertree (2x3, capacity 64): keygen builds 1 tree (15 ms); 12 signatures touched 3 trees; signature 4496 B.

## References
- L. Lamport, *Constructing Digital Signatures from a One Way Function*, SRI TR CSL-98, 1979.
- R. Merkle, *A Certified Digital Signature*, CRYPTO 1989.
- A. Hülsing, *W-OTS+ - Shorter Signatures for Hash-Based Signature Schemes*, AFRICACRYPT 2013.
- A. Hülsing et al., *XMSS: A Practical Forward Secure Signature Scheme Based on Minimal Security Assumptions*; RFC 8391.
- D. Bernstein et al., *SPHINCS: Practical Stateless Hash-Based Signatures*, EUROCRYPT 2015.

---

**Author:** Dr. Kainat Rizwan

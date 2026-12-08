# Polar Codes: Successive Cancellation and List Decoding

## Overview
A from-scratch implementation of Arikan's polar codes in NumPy: the `O(N log N)` polar transform, channel construction (exact BEC, Bhattacharyya bound, Gaussian approximation for BI-AWGN), SC decoding, vectorised successive-cancellation list (SCL) decoding with exact or min-sum metrics, CRC-aided list selection, and Monte-Carlo FER simulation over AWGN and erasure channels.

## How it works
* **Transform.** `x = u F^{⊗n}` with `F = [[1,0],[1,1]]`, computed with butterflies; recursively `x = (enc(a)⊕enc(b), enc(b))` for `u = (a, b)`.
* **Polarisation.** Synthetic channel `i` is "minus" (worse) or "plus" (better) depending on the bits of `i`. For the BEC the erasure probabilities follow `z → 2z − z²` and `z → z²`; the Bhattacharyya bound uses the same recursion; Gaussian approximation tracks LLR means with Trifonov's `φ` function (inverted by bisection). The `K` best channels carry information, the rest are frozen to 0.
* **SC decoding.** Recursively decode `a` with `f(L1,L2)` (min-sum or exact), re-encode to get `x_a`, then decode `b` with `g = L2 + (−1)^{x_a} L1`.
* **SCL decoding.** All paths are processed as rows of 2-D arrays; at each information leaf every path forks and the `L` best by path metric survive. With `exact=True` the metric is `log(1+e^{−sL})`, so a list of size `2^K` is a maximum-likelihood decoder (verified against brute force). A CRC outer code picks the best valid path.

## Complexity
| Operation | Time | Space |
|---|---|---|
| Encoding | O(N log N) | O(N) |
| SC decoding | O(N log N) | O(N) |
| SCL decoding (list L) | O(L N log N) | O(L N) |
| BEC / Bhattacharyya construction | O(N) | O(N) |
| Gaussian approximation | O(N · iters) | O(N) |

## Usage
```python
import numpy as np
from polar_codes import PolarCode, awgn_channel, ebn0_to_sigma

code = PolarCode(128, 56, design_ebn0_db=2.0, crc="crc8")
rng = np.random.default_rng(0)
msg = rng.integers(0, 2, 56, dtype=np.uint8)
llr = awgn_channel(code.encode(msg), ebn0_to_sigma(2.0, code.rate), rng)
print((code.decode(llr, list_size=8) == msg).all())
```

## Results
`python examples/demo.py` (N=128, K=64, 300 frames per point, BPSK/AWGN):

| Eb/N0 (dB) | SC | SCL-8 | CRC-8 + SCL-8 |
|---|---|---|---|
| 1.0 | 0.397 | 0.267 | 0.233 |
| 2.0 | 0.157 | 0.087 | 0.030 |
| 3.0 | 0.020 | 0.013 | 0.000 |

For N=128 over BEC(0.5), 29 channels have erasure probability below 1e-3 and 29 above 0.999. Over a BEC-designed code, SC FER is 0.035 at ε=0.30, 0.360 at ε=0.40 and 0.620 at ε=0.45. The Gaussian-approximation and Bhattacharyya information sets overlap in 63 of 64 positions. The demo runs in about 6 s.

Run tests with `python -m pytest -q`.

## References
* E. Arikan, "Channel Polarization: A Method for Constructing Capacity-Achieving Codes for Symmetric Binary-Input Memoryless Channels," IEEE Trans. Inf. Theory, 2009.
* I. Tal, A. Vardy, "List Decoding of Polar Codes," IEEE Trans. Inf. Theory, 2015.
* P. Trifonov, "Efficient Design and Decoding of Polar Codes," IEEE Trans. Commun., 2012.
* A. Balatsoukas-Stimming et al., "LLR-Based Successive Cancellation List Decoding of Polar Codes," IEEE Trans. Signal Process., 2015.

---

**Author:** Dr. Kainat Rizwan

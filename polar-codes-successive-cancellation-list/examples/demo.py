"""Polar code demo: construction quality and SC / SCL / CRC-aided SCL error rates."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from polar_codes import (PolarCode, bec_erasure_probabilities, design_awgn_bhattacharyya,
                         design_awgn_ga, design_bec, simulate_awgn, simulate_bec)

N, K = 128, 64
EBN0 = [1.0, 2.0, 3.0]
FRAMES = 300


def main() -> None:
    t0 = time.time()
    z = bec_erasure_probabilities(N, 0.5)
    print(f"BEC(0.5) polarisation, N={N}: {np.sum(z < 1e-3)} near-perfect, "
          f"{np.sum(z > 1 - 1e-3)} near-useless channels, capacity sum {np.sum(1 - z):.2f}")
    ga = design_awgn_ga(N, K, 2.0)
    bh = design_awgn_bhattacharyya(N, K, 2.0)
    bc = design_bec(N, K, 0.5)
    print(f"Info-set overlap  GA/Bhattacharyya: {(ga & bh).sum()}/{K}   GA/BEC: {(ga & bc).sum()}/{K}")

    sc = PolarCode(N, K, 2.0)
    crc = PolarCode(N, K - 8, 2.0, crc="crc8")  # same N, same total information set size
    print(f"\nFER over BPSK/AWGN, (N,K)=({N},{K}), {FRAMES} frames per point")
    print(f"{'Eb/N0':>6} {'SC':>8} {'SCL-8':>8} {'CRC+SCL-8':>10}")
    for e in EBN0:
        a = simulate_awgn(sc, e, FRAMES, 1, seed=1).fer
        b = simulate_awgn(sc, e, FRAMES, 8, seed=1).fer
        c = simulate_awgn(crc, e, FRAMES, 8, seed=1).fer
        print(f"{e:6.1f} {a:8.3f} {b:8.3f} {c:10.3f}")

    print("\nFER over BEC, same code")
    for eps in (0.3, 0.4, 0.45):
        r = simulate_bec(PolarCode(N, K, info_mask=design_bec(N, K, 0.45)), eps, 200, 1, seed=2)
        print(f"  eps={eps:.2f}  SC FER={r.fer:.3f}")
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

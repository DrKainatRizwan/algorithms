"""Demo: CP, Tucker, power method, completion and rank selection."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from tensor_decomp import *


def main() -> None:
    t0 = time.time()
    print("== CP-ALS on a noisy rank-4 tensor (30x30x30) ==")
    t, w, f = random_cp_tensor((30, 30, 30), 4, seed=1)
    for snr in (40, 20, 10):
        noisy = add_noise(t, snr, seed=2)
        res = cp_als_restarts(noisy, 4, n_restarts=4, n_iter=300)
        print(f"SNR {snr:>2} dB  rel.err {res.errors[-1]:.4f}  "
              f"FMS {factor_match_score(w, f, res.weights, res.factors):.4f}  iters {res.n_iter}")

    print("\n== Tucker: HOSVD vs ST-HOSVD vs HOOI (40x40x40, ranks 5) ==")
    tt, _, _ = random_tucker_tensor((40, 40, 40), (5, 5, 5), seed=3)
    noisy = add_noise(tt, 8, seed=4)
    for name, fn in (("HOSVD", hosvd), ("ST-HOSVD", st_hosvd), ("HOOI", hooi)):
        s = time.perf_counter()
        r = fn(noisy, (5, 5, 5))
        el = time.perf_counter() - s
        print(f"{name:<9} rel.err {relative_error(noisy, r.to_tensor()):.5f}  {el*1e3:6.1f} ms")
    print(f"compression ratio {compression_ratio((40,)*3, (5,)*3):.1f}x")

    print("\n== Tensor power method (dim 10, 5 components) ==")
    s3, lam, _ = orthogonal_symmetric_tensor(10, 5, seed=5)
    lams, _ = tensor_power_method(s3, 5, seed=0)
    print("true     :", np.round(lam, 4))
    print("recovered:", np.round(lams, 4))

    print("\n== CP tensor completion (16^3, rank 3) ==")
    ct, _, _ = random_cp_tensor((16, 16, 16), 3, seed=6)
    for frac in (0.6, 0.4, 0.25):
        mask = low_rank_mask(ct.shape, frac, seed=7)
        rec = cp_complete(ct, mask, 3, n_outer=60).to_tensor()
        miss = ~mask
        e = np.linalg.norm((rec - ct)[miss]) / np.linalg.norm(ct[miss])
        print(f"observed {frac:.0%}: error on missing entries {e:.4f}")

    print("\n== Rank selection (true rank 3, SNR 25 dB) ==")
    rt, _, _ = random_cp_tensor((12, 12, 12), 3, seed=8)
    scan = rank_scan(add_noise(rt, 25, seed=9), 5)
    for r, d in scan.items():
        print(f"rank {r}: err {d['error']:.4f}  CORCONDIA {d['corcondia']:10.4g}")
    print(f"\ntotal {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""Benchmark product formulas and qDRIFT on a transverse-field Ising chain."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hamiltonian_sim import *  # noqa: E402


def main() -> None:
    t0 = time.time()
    n, t = 5, 1.0
    h = transverse_field_ising(n, 1.0, 1.0)
    print(f"TFIM chain n={n}, {len(h)} Pauli terms, lambda={h.one_norm:.1f}, "
          f"sum||[Hj,Hk]||={h.commutator_sum():.1f}\n")

    ex = exact_unitary(h, t)
    print("Operator-norm error vs steps (t=1)")
    print(f"{'steps':>6} {'order1':>11} {'order2':>11} {'order4':>11} {'bound1':>11}")
    steps_list = [2, 4, 8, 16, 32]
    cols = {o: [operator_error(trotter_unitary(h, t, r, o), ex) for r in steps_list] for o in (1, 2, 4)}
    for i, r in enumerate(steps_list):
        print(f"{r:>6} {cols[1][i]:>11.3e} {cols[2][i]:>11.3e} {cols[4][i]:>11.3e} "
              f"{first_order_bound(h, t, r):>11.3e}")
    for o in (1, 2, 4):
        print(f"fitted order {o}: {fit_order(steps_list, cols[o]):.2f}")

    print("\nRotations needed for operator error <= 1e-3")
    for o in (1, 2, 4, 6):
        r = steps_for_error(h, t, 1e-3, o)
        print(f"  order {o}: {r:>4} steps, {total_rotations(h, o, r):>6} rotations")
    n_q = qdrift_samples_needed(h, t, 1e-3)
    print(f"  qDRIFT  : {n_q:>4} samples (diamond-norm guarantee 2*lambda^2*t^2/N)")

    print("\nqDRIFT averaged-channel error (n=3 chain, exact superoperator)")
    h3 = transverse_field_ising(3)
    for N in (10, 20, 40, 80, 160):
        print(f"  N={N:>4}: {qdrift_channel_error(h3, 0.5, N):.3e}")
    single, avg = sampled_state_error(h3, random_state(3, 1), 0.5, 40, trials=200, seed=0)
    print(f"  N=40 sampled: single-circuit trace distance {single:.3e}, averaged ensemble {avg:.3e}")

    print("\nQuench dynamics, n=10 all-up Z state, <Z_0> (order 2, 20 steps vs Taylor reference)")
    n = 10
    hq = transverse_field_ising(n, 1.0, 0.7)
    psi = product_state(n, 0)
    z0 = PauliSum.from_dict({"Z" + "I" * (n - 1): 1.0})
    for tt in (0.5, 1.0, 2.0, 4.0):
        ref = evolve_taylor(hq, psi, tt)
        app = evolve(hq, psi, tt, 20, 2)
        print(f"  t={tt:3.1f}: exact {z0.expectation(ref):+.5f}  trotter {z0.expectation(app):+.5f}  "
              f"infidelity {infidelity(ref, app):.2e}")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

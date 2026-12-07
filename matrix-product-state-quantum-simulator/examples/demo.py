"""Demo: MPS circuit simulation, truncation/fidelity trade-off, and DMRG."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mps_sim import (dmrg, fidelity, ghz_circuit, heisenberg_mpo, random_brickwork,
                     shallow_variational, tfim_exact_energy, tfim_mpo)


def main() -> None:
    print("== 1. GHZ state on 100 qubits (dense vector would need 2^100 amplitudes) ==")
    m = ghz_circuit(100).run_mps()
    print(f"max bond dim = {m.max_bond_dim()}, S(50|50) = {m.entropy(50):.6f} (ln2 = {np.log(2):.6f})")
    shots = m.sample(200, np.random.default_rng(0))
    print(f"200 shots: all-zeros {shots.count('0' * 100)}, all-ones {shots.count('1' * 100)}, other {sum(s not in ('0' * 100, '1' * 100) for s in shots)}")

    print("\n== 2. Haar-random brickwork, n=12, depth 12: fidelity vs bond dimension ==")
    rng = np.random.default_rng(1)
    c = random_brickwork(12, 12, rng)
    exact = c.run_dense().vector()
    print(f"{'chi':>5} {'true fidelity':>14} {'estimate':>10} {"sum disc.":>10}")
    for chi in (4, 8, 16, 32, 64):
        m = c.run_mps(max_bond=chi)
        v = m.to_statevector()
        f = fidelity(exact, v / np.linalg.norm(v))
        print(f"{chi:>5} {f:>14.6f} {m.record.fidelity_estimate:>10.6f} {m.record.total_discarded:>10.2e}")

    print("\n== 3. Shallow variational circuit, n=60, 4 layers (low entanglement) ==")
    t0 = time.perf_counter()
    m = shallow_variational(60, 4, np.random.default_rng(2)).run_mps(max_bond=16)
    print(f"chi_max = {m.max_bond_dim()}, middle entropy = {m.entropy(30):.4f}, "
          f"discarded = {m.record.total_discarded:.2e}, time = {time.perf_counter() - t0:.2f}s")

    print("\n== 4. DMRG ground states ==")
    for n in (16, 32):
        t0 = time.perf_counter()
        r = dmrg(tfim_mpo(n, 1.0, 1.0), chi_max=32, sweeps=8)
        ex = tfim_exact_energy(n)
        print(f"critical TFIM n={n}: E={r.energy:.10f} exact={ex:.10f} err={abs(r.energy - ex):.1e} "
              f"S(mid)={r.mps.entropy(n // 2):.4f} sweeps={len(r.energies)} ({time.perf_counter() - t0:.2f}s)")
    r = dmrg(heisenberg_mpo(40), chi_max=32, sweeps=8)
    print(f"Heisenberg n=40: E/site = {r.energy / 40:.6f} (bulk Bethe-ansatz limit {1 - 4 * np.log(2):.6f}, open-boundary offset), "
          f"S(mid) = {r.mps.entropy(20):.4f}")

    print("\n== 5. Entropy of TFIM ground state (n=32, chi=32) vs transverse field ==")
    for g in (0.5, 1.0, 2.0):
        r = dmrg(tfim_mpo(32, 1.0, g), chi_max=32, sweeps=6)
        print(f"g={g:3.1f}  S(mid) = {r.mps.entropy(16):.4f}")


if __name__ == "__main__":
    main()

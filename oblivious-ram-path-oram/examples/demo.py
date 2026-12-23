"""Access-pattern attacks on encrypted storage, and how ORAM stops them."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oblivious_storage import (  # noqa: E402
    DirectStore,
    IntegrityError,
    LinearScanORAM,
    PathORAM,
    RecursivePositionMap,
    SquareRootORAM,
    chi_square_uniformity,
    frequency_attack,
    markov_attack,
    recovery_accuracy,
    zipf_distribution,
)


def run(oram, workload):
    for address in workload:
        oram.read(address)
    return oram


def attacks() -> None:
    n = 32
    rng = np.random.default_rng(7)
    prior = zipf_distribution(n, 1.1)
    zipf = rng.choice(n, 4000, p=prior).tolist()
    transition = rng.dirichlet(np.full(n, 0.15), size=n)
    markov = [0]
    for _ in range(3999):
        markov.append(int(rng.choice(n, p=transition[markov[-1]])))

    print("1. Fraction of accesses identified by the server (N=32, 4000 reads)")
    print(f"   {'scheme':<12}{'frequency':>11}{'Markov':>9}")
    for name, scheme in (("direct", DirectStore), ("path-oram", PathORAM)):
        scores = []
        for workload, attack, knowledge in (
            (zipf, frequency_attack, prior),
            (markov, markov_attack, transition),
        ):
            oram = run(scheme(n, 16, seed=1), workload)
            if isinstance(oram, PathORAM):
                seen = oram.leaf_history
            else:
                seen = [s for op, s in oram.server.trace if op == "R"]
            guess = attack(seen, knowledge)
            scores.append(recovery_accuracy(guess, seen, workload))
        print(f"   {name:<12}{scores[0]:>11.3f}{scores[1]:>9.3f}")
    print(f"   (always guessing the most popular block: {prior.max():.3f} on Zipf)")


def overheads() -> None:
    print("\n2. Server cost per logical access, 32-byte blocks")
    print(f"   {'N':>5} {'scheme':<12}{'slots':>9}{'KiB':>8}{'ms':>8}")
    rng = np.random.default_rng(1)
    for n in (64, 256, 1024):
        for name, scheme, ops in (("linear", LinearScanORAM, 40),
                                  ("square-root", SquareRootORAM, 0),
                                  ("path-oram", PathORAM, 500)):
            oram = scheme(n, 32, record_trace=False)
            if isinstance(oram, SquareRootORAM):
                if n > 256:
                    continue
                ops = 2 * oram.s  # two full epochs, including reshuffles
            workload = rng.integers(0, n, ops).tolist()
            start = time.perf_counter()
            run(oram, workload)
            elapsed = 1000 * (time.perf_counter() - start) / ops
            server = oram.server
            print(f"   {n:>5} {name:<12}{(server.reads + server.writes) / ops:>9.0f}"
                  f"{server.bytes_moved / ops / 1024:>8.1f}{elapsed:>8.2f}")


def stash_study() -> None:
    print("\n3. Stash size after eviction (N=256, 4000 cyclic reads)")
    print(f"   {'Z':>3}{'mean':>9}{'p99':>7}{'max':>6}")
    for z in (2, 3, 4, 5):
        oram = run(PathORAM(256, 8, bucket_size=z, seed=2, record_trace=False),
                   [i % 256 for i in range(4000)])
        history = np.array(oram.stash_history)
        print(f"   {z:>3}{history.mean():>9.2f}{np.percentile(history, 99):>7.0f}"
              f"{history.max():>6}")


def extras() -> None:
    oram = run(PathORAM(64, 8, seed=3, record_trace=False), [5] * 6400)
    stat, p = chi_square_uniformity(oram.leaf_history, oram.leaves)
    print(f"\n4. One block read 6400 times: leaf chi-square={stat:.1f} "
          f"(63 dof), p={p:.3f}")
    leaky = run(PathORAM(64, 8, seed=3, remap=False, record_trace=False),
                [5] * 6400)
    print(f"   same without remapping: {len(set(leaky.leaf_history))} distinct leaves")

    inner = RecursivePositionMap(1024, fanout=16, threshold=8, seed=4,
                                 bucket_size=4)
    rec = PathORAM(1024, 32, position_map=inner, record_trace=False)
    print(f"\n5. Recursion (N=1024): client map {rec.client_map_entries} entries "
          "instead of 1024")

    guarded = PathORAM(64, 16, verify=True)
    guarded.write(9, b"balance=100")
    snapshot = list(guarded.server.slots), list(guarded.hashes)
    guarded.write(9, b"balance=5")
    guarded.server.slots, guarded.hashes = snapshot
    try:
        guarded.read(9)
        print("6. Rollback went unnoticed")
    except IntegrityError as error:
        print(f"6. Server rolled back its state -> {error}")


if __name__ == "__main__":
    attacks()
    overheads()
    stash_study()
    extras()

"""Benchmark every attack against one victim, then test the two defences."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from blackbox_attacks import (
    MLP, Oracle, RandomisedInputOracle, StatefulDetector, StatefulOracle,
    boundary_attack, dct_basis, evaluate_attack, hopskipjump, make_dataset,
    mi_fgsm, nes_attack, select_correct, simba_attack, square_attack,
    train_substitute,
)

EPS = 0.1
BUDGET = 3000
N = 30


def row(name, s):
    print(f"{name:<22}{s.success_rate:>8.0%}{s.median_queries:>10.0f}"
          f"{s.mean_queries:>9.0f}{s.median_l2:>10.3f}")


def main() -> None:
    started = time.time()
    x, y = make_dataset(4000, seed=1)
    xt, yt = make_dataset(1000, seed=2)
    model = MLP((144, 96, 64, 5), seed=0).fit(x, y, epochs=12)
    cx, cy = select_correct(model, xt, yt, N)
    print(f"victim test accuracy: {model.accuracy(xt, yt):.3f}")
    print(f"{N} correctly classified images, budget {BUDGET} queries, eps = {EPS}\n")

    basis = dct_basis(12, 8)
    linf = {
        "NES (Linf)": lambda o, a, b, i: nes_attack(o, a, b, EPS, seed=i),
        "Square (Linf)": lambda o, a, b, i: square_attack(o, a, b, EPS, seed=i),
    }
    others = {
        "SimBA pixel (L2)": lambda o, a, b, i: simba_attack(o, a, b, step=0.3, seed=i),
        "SimBA DCT (L2)": lambda o, a, b, i: simba_attack(o, a, b, step=0.3, basis=basis, seed=i),
    }
    header = f"{'attack':<22}{'success':>8}{'median q':>10}{'mean q':>9}{'median L2':>10}"
    print("Score-based")
    print(header)
    for name, attack in {**linf, **others}.items():
        row(name, evaluate_attack(attack, lambda: Oracle(model, BUDGET), cx, cy))

    print("\nDecision-based (labels only, first 10 images, success means L2 <= 1.2)")
    print(header)
    for name, fn in (("Boundary", boundary_attack), ("HopSkipJump", hopskipjump)):
        row(name, evaluate_attack(
            lambda o, a, b, i: fn(o, a, b, seed=i),
            lambda: Oracle(model, BUDGET), cx[:10], cy[:10], max_l2=1.2))

    print("\nTransfer (MI-FGSM, no queries at attack time)")
    oracle = Oracle(model)
    sub = train_substitute(oracle, make_dataset(200, seed=5)[0], (144, 64, 5), rounds=4)
    adv = mi_fgsm([sub], cx, cy, EPS)
    white = mi_fgsm([model], cx, cy, EPS)
    print(f"substitute trained with {oracle.queries} label queries, "
          f"agreement {np.mean(sub.predict(xt) == model.predict(xt)):.3f}")
    print(f"transfer success {np.mean(model.predict(adv) != cy):.0%}   "
          f"white-box reference {np.mean(model.predict(white) != cy):.0%}")

    print("\nRandom noise defence")
    print(f"{'noise':<8}{'clean acc':>10}{'NES':>8}{'Square':>8}")
    for noise in (0.0, 0.02, 0.05):
        defended = RandomisedInputOracle(model, noise, seed=1)
        acc = np.mean(defended.labels(xt) == yt)
        rates = []
        for attack in linf.values():
            res = evaluate_attack(
                attack, lambda: RandomisedInputOracle(model, noise, BUDGET, seed=2), cx, cy)
            # Judge the returned image on the clean model, not on one noisy draw.
            rates.append(np.mean([model.predict(r.x_adv)[0] != t for r, t in zip(res.results, cy)]))
        print(f"{noise:<8}{acc:>10.3f}{rates[0]:>8.0%}{rates[1]:>8.0%}")

    print("\nStateful detection (k = 10 nearest previous queries)")
    detector = StatefulDetector(k=10)
    detector.calibrate(make_dataset(1000, seed=8)[0])
    StatefulOracle(model, detector).labels(xt)
    print(f"benign traffic: {len(detector.detections)} flags in {detector.seen} queries")
    for name, attack in {**linf, "HopSkipJump": lambda o, a, b, i: hopskipjump(o, a, b, seed=i)}.items():
        detector.reset()
        attack(StatefulOracle(model, detector, BUDGET), cx[0], int(cy[0]), 0)
        first = detector.detections[0] if detector.detections else None
        print(f"{name:<16} first flag at query {first}, "
              f"total flags {len(detector.detections)} in {detector.seen} queries")
    print(f"\nfinished in {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()

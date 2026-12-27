"""Delete data from trained models and check that it is really gone."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from machine_unlearning import (  # noqa: E402
    CertifiedRemover, LiRAAuditor, LogisticObjective, SISAEnsemble, auc, flip_labels,
    gradient_ascent_unlearn, make_classification, parameter_change, tpr_at_fpr,
)


def certified_section() -> None:
    print("== Certified removal (n=4000, d=20, eps=1, delta=1e-4) ==")
    data = make_classification(4000, 20, np.random.default_rng(0))
    order = np.random.default_rng(1).permutation(4000)
    print(f"{'sigma':>6} {'accuracy':>9} {'requests':>9} {'retrains':>9} {'ms/request':>11}")
    for sigma in (0.1, 1.0, 10.0):
        remover = CertifiedRemover(data, lam=1e-3, sigma=sigma, seed=2)
        start = time.perf_counter()
        for i in order[:100]:
            remover.remove([i])
        ms = 10 * (time.perf_counter() - start)
        acc = remover.objective.accuracy(remover.w, data)
        print(f"{sigma:6.1f} {acc:9.3f} {100:9d} {remover.retrain_count:9d} {ms:11.2f}")


def influence_section() -> None:
    print("\n== Parameter change after deleting the k highest-loss points ==")
    data = make_classification(2000, 20, np.random.default_rng(3))
    obj = LogisticObjective(1e-3)
    w = obj.fit(data)
    ranked = np.argsort(-obj.losses(w, data))
    print(f"{'k':>5} {'influence rel.err':>18} {'newton rel.err':>15}")
    for k in (1, 20, 200, 600):
        truth = obj.fit(data.without(ranked[:k])) - w
        errors = [
            np.linalg.norm(parameter_change(obj, w, data, ranked[:k], m) - truth)
            / np.linalg.norm(truth)
            for m in ("influence", "newton")
        ]
        print(f"{k:5d} {errors[0]:18.4f} {errors[1]:15.4f}")


def sisa_section() -> None:
    print("\n== SISA exact unlearning (n=6000, 50 single-point requests) ==")
    data = make_classification(8000, 20, np.random.default_rng(4))
    train, test = data.subset(np.arange(6000)), data.subset(np.arange(6000, 8000))
    victims = np.random.default_rng(5).permutation(6000)[:50]
    print(f"{'shards':>6} {'slices':>6} {'test acc':>9} {'grad evals/request':>19} {'speed-up':>9}")
    baseline = None
    for shards, slices in ((1, 1), (1, 8), (4, 1), (4, 8), (16, 8)):
        # Epochs per stage are chosen so initial training costs about the same.
        epochs = {1: 9, 8: 2}[slices]
        model = SISAEnsemble(shards, slices, epochs=epochs, seed=6).fit(train)
        acc = model.accuracy(test)
        work = np.mean([model.unlearn([int(i)]).gradient_evaluations for i in victims])
        baseline = baseline or work
        print(f"{shards:6d} {slices:6d} {acc:9.3f} {work:19.0f} {baseline / work:8.1f}x")


def audit_section() -> None:
    print("\n== LiRA audit on mislabelled canaries (n=300, d=40, 64 shadows) ==")
    base = make_classification(300, 40, np.random.default_rng(7))
    canaries = np.arange(80)
    data = flip_labels(base, canaries)
    obj = LogisticObjective(1e-3)
    auditor = LiRAAuditor(
        data, canaries, lambda d, _: obj.fit(d), shadows=64, seed=8
    )
    test = make_classification(300, 40, np.random.default_rng(7))
    retrained = obj.fit(data.without(canaries))
    rows: dict[str, list[tuple[float, ...]]] = {}
    splits = np.random.default_rng(9)
    # Average over random forget/unseen splits: one split of 40 v 40 is noisy.
    for _ in range(20):
        order = splits.permutation(canaries)
        forget, unseen = order[:40], order[40:]
        present = data.without(unseen)
        w = obj.fit(present)
        # Positions of the forget points inside the reduced dataset.
        kept = np.setdiff1d(np.arange(len(data)), unseen)
        position = np.searchsorted(kept, forget)
        models = {
            "no unlearning": w,
            "gradient ascent": gradient_ascent_unlearn(
                obj, w, data.subset(forget), 0.2, 20
            ),
            "newton update": w + parameter_change(obj, w, present, position),
            "retrain from scratch": obj.fit(present.without(position)),
        }
        for name, model in models.items():
            scores = auditor.scores(model)
            members, others = scores[forget], scores[unseen]
            rows.setdefault(name, []).append((
                auc(members, others),
                tpr_at_fpr(members, others, 0.1),
                obj.accuracy(model, test),
                float(np.linalg.norm(model - retrained)),
            ))
    print(f"{'method':<22} {'AUC':>6} {'TPR@10%FPR':>11} {'accuracy':>9} {'|w-retrain|':>12}")
    for name, values in rows.items():
        a, t, acc, dist = np.mean(values, axis=0)
        print(f"{name:<22} {a:6.3f} {t:11.3f} {acc:9.3f} {dist:12.3f}")

def main() -> None:
    start = time.perf_counter()
    certified_section()
    influence_section()
    sisa_section()
    audit_section()
    print(f"\nTotal time: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()

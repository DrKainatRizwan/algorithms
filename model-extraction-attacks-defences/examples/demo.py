"""Run every attack against a small victim and print what was stolen."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_extraction import (  # noqa: E402
    DecisionTree, ExtractionDetector, Oracle, ReLUNet, SoftmaxRegression,
    extract_label_only_linear, extract_relu_network, extract_softmax,
    extract_surrogate, extract_tree, fidelity, make_blobs, noisy, reverse_sigmoid,
    rounded, top1_only, train_mlp,
)


def linear_demo() -> None:
    print("== Softmax regression (d=20, 4 classes) ==")
    victim = SoftmaxRegression.random(20, 4, seed=1)
    test = np.random.default_rng(9).normal(size=(2000, 20))
    truth = victim.predict_proba(test)
    for name, api, n in [("exact probabilities", victim.predict_proba, 21),
                         ("rounded to 4 dp", rounded(victim.predict_proba, 4), 21),
                         ("rounded to 4 dp", rounded(victim.predict_proba, 4), 500),
                         ("rounded to 2 dp", rounded(victim.predict_proba, 2), 500)]:
        stolen = extract_softmax(Oracle(api), 20, n)
        err = np.abs(stolen.predict_proba(test) - truth).mean()
        print(f"  {name:20s} queries={n:4d}  mean |dp|={err:.2e}")
    w = victim.weights[1] - victim.weights[0]
    b = victim.bias[1] - victim.bias[0]
    oracle = Oracle(lambda x: (x @ w + b > 0).astype(int))
    w_hat, b_hat = extract_label_only_linear(oracle, 20)
    err = np.linalg.norm(np.append(w_hat, b_hat) - np.append(w, b) / np.linalg.norm(w))
    print(f"  labels only (binary) queries={oracle.queries:4d}  parameter error={err:.1e}")


def relu_demo() -> None:
    print("\n== Exact ReLU network extraction ==")
    for dim, hidden in [(8, 8), (16, 16), (32, 24)]:
        victim = ReLUNet.random(dim, hidden, seed=2)
        oracle = Oracle(victim)
        t = time.perf_counter()
        stolen = extract_relu_network(oracle, dim)
        x = np.random.default_rng(3).uniform(-2, 2, (5000, dim))
        print(f"  d={dim:2d} h={hidden:2d} neurons={len(stolen.signs):2d} "
              f"queries={oracle.queries:6d} max error={np.abs(stolen(x) - victim(x)).max():.1e} "
              f"({time.perf_counter() - t:.2f}s)")


def tree_demo() -> None:
    print("\n== Decision tree path finding ==")
    for dim, depth in [(4, 4), (6, 6)]:
        victim = DecisionTree.random(dim, depth, seed=4)
        oracle = Oracle(victim.predict)
        stolen = extract_tree(oracle, dim)
        x = np.random.default_rng(5).random((5000, dim))
        print(f"  d={dim} depth={depth} leaves={len(stolen.ids)}/{victim.n_leaves} "
              f"queries={oracle.queries:6d} agreement={np.mean(stolen.predict(x) == victim.predict(x)):.4f}")


def surrogate_demo() -> None:
    print("\n== Surrogate training (d=20, 5 classes) ==")
    x, y = make_blobs(4000, 20, 5, seed=0, spread=0.7)
    test, test_y = make_blobs(2000, 20, 5, seed=1, spread=0.7)
    victim = train_mlp(x, y, 5, epochs=20)
    print(f"  victim accuracy {np.mean(victim.predict_proba(test).argmax(1) == test_y):.3f}")
    for strategy in ("random", "uncertainty", "jacobian"):
        for budget in (200, 1000):
            stolen = extract_surrogate(Oracle(victim.predict_proba), 20, budget, strategy,
                                       epochs=25)
            print(f"  {strategy:12s} budget={budget:5d} fidelity={fidelity(victim, stolen, test):.3f}")
    print("  -- defended APIs, random queries, budget 1000 --")
    api = victim.predict_proba
    for name, defended in [("top-1 only", top1_only(api)), ("noise 0.2", noisy(api, 0.2)),
                           ("reverse sigmoid", reverse_sigmoid(api))]:
        stolen = extract_surrogate(Oracle(defended), 20, 1000, epochs=25)
        print(f"  {name:16s} fidelity={fidelity(victim, stolen, test):.3f}")

    print("\n== Query-stream detection ==")
    rng = np.random.default_rng(6)
    seeds = test[:40]
    synthetic = np.vstack([seeds + 0.05 * k for k in range(10)])
    streams = {"benign": make_blobs(400, 20, 5, seed=8, spread=0.7)[0],
               "line-search": synthetic,
               "random+jitter": np.vstack([rng.normal(0, 3, (200, 20)),
                                           test[0] + rng.normal(0, 0.01, (200, 20))])}
    for name, stream in streams.items():
        detector = ExtractionDetector()
        detector.observe(stream, victim.predict_proba(stream).argmax(1))
        print(f"  {name:14s} W'={detector.statistic():.3f} flagged={detector.is_attack()}")


if __name__ == "__main__":
    start = time.perf_counter()
    linear_demo()
    relu_demo()
    tree_demo()
    surrogate_demo()
    print(f"\ntotal {time.perf_counter() - start:.1f}s")

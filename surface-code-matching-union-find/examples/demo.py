"""Compare decoders on the rotated surface code."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from surface_code import (  # noqa: E402
    MatchingDecoder,
    MaximumLikelihoodDecoder,
    RotatedSurfaceCode,
    UnionFindDecoder,
    code_capacity_graph,
    estimate_logical_error,
    fit_threshold,
    phenomenological_graph,
)

DECODERS = (("matching", MatchingDecoder), ("union-find", UnionFindDecoder))


def exact_comparison() -> None:
    print("Exact logical error rates, code capacity")
    print(f"{'d':>2} {'p':>5} {'max-lik':>9} {'matching':>9} {'union-find':>10}")
    for d in (3, 5):
        for p in (0.05, 0.10):
            graph = code_capacity_graph(RotatedSurfaceCode(d), p)
            ml = MaximumLikelihoodDecoder(graph)
            values = [ml.failure_rate_of(cls(graph)) for _, cls in DECODERS]
            print(f"{d:>2} {p:>5.2f} {ml.logical_error_rate():>9.5f} "
                  f"{values[0]:>9.5f} {values[1]:>10.5f}")


def sweep(title: str, builder, probabilities, distances, shots: int) -> None:
    print(f"\n{title} ({shots} shots per point)")
    for name, cls in DECODERS:
        data = []
        start = time.perf_counter()
        print(f"  {name}")
        print("    d \\ p " + "".join(f"{p:>8.3f}" for p in probabilities))
        for d in distances:
            row = []
            for k, p in enumerate(probabilities):
                graph = builder(RotatedSurfaceCode(d), p)
                est = estimate_logical_error(graph, cls(graph), shots, seed=100 * d + k)
                row.append(est.rate)
                data.append((d, p, est.rate))
            print(f"    {d:<5} " + "".join(f"{r:>8.4f}" for r in row))
        ds, ps, ys = np.array(data).T
        weights = np.sqrt(shots / np.maximum(ys * (1 - ys), 1.0 / shots))
        fit = fit_threshold(ds, ps, ys, weights)
        print(f"    fitted threshold {fit.threshold:.4f}, nu {fit.nu:.2f} "
              f"[{time.perf_counter() - start:.1f}s]")


def latency() -> None:
    print("\nMean decoding time per shot, code capacity p = 0.08")
    for d in (5, 9, 13):
        graph = code_capacity_graph(RotatedSurfaceCode(d), 0.08)
        syndromes, _ = graph.sample(np.random.default_rng(0), 300)
        cells = []
        for name, cls in DECODERS:
            decoder = cls(graph)
            for s in syndromes:  # warm the path cache
                decoder.decode(s)
            start = time.perf_counter()
            for s in syndromes:
                decoder.decode(s)
            cells.append(f"{name} {1000 * (time.perf_counter() - start) / 300:.3f} ms")
        print(f"  d={d:<3} " + "   ".join(cells))


if __name__ == "__main__":
    exact_comparison()
    sweep("Code-capacity noise", code_capacity_graph,
          (0.08, 0.09, 0.10, 0.11, 0.12), (5, 7, 9), 3000)
    sweep("Phenomenological noise, d rounds", phenomenological_graph,
          (0.020, 0.025, 0.030, 0.035), (3, 5, 7), 1200)
    latency()

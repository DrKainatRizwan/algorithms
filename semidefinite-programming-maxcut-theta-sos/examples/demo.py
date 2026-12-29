"""Demonstration of the semidefinite programming toolkit."""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conic_relax import (Graph, brute_force_maxcut, cycle_graph, goemans_williamson,
                         independence_number, is_sos, lovasz_theta, maxcut_sdp,
                         minimize_polynomial, mixing_method, paley_graph, petersen_graph,
                         random_graph, strong_product, triangle_cutting_planes)


def maxcut_section() -> None:
    print("== Max-Cut: relaxation, rounding, exact optimum ==")
    print(f"{'graph':<16}{'opt':>7}{'SDP':>9}{'GW best':>9}{'GW mean/opt':>13}{'+triangles':>12}")
    cases: list[tuple[str, Graph]] = [
        ("C5", cycle_graph(5)), ("Petersen", petersen_graph()),
        ("G(16,0.5) w", random_graph(16, 0.5, seed=1, weighted=True)),
        ("G(18,0.4)", random_graph(18, 0.4, seed=2)),
        ("Paley 17", paley_graph(17))]
    for name, graph in cases:
        opt, _ = brute_force_maxcut(graph)
        res = goemans_williamson(graph, rounds=200, seed=0)
        _, bounds = triangle_cutting_planes(graph, max_rounds=5)
        print(f"{name:<16}{opt:>7.0f}{res.upper_bound:>9.3f}{res.value:>9.0f}"
              f"{res.mean_rounded / opt:>13.3f}{bounds[-1]:>12.3f}")


def scaling_section() -> None:
    print("\n== Interior point vs low-rank mixing method (G(n, 8/n)) ==")
    print(f"{'n':>5}{'IPM bound':>12}{'IPM s':>8}{'mix obj':>11}{'mix bound':>11}{'mix s':>8}")
    for n in (50, 100, 200, 800):
        graph = random_graph(n, 8 / n, seed=n)
        ipm = ("-", "-")
        if n <= 200:
            start = time.perf_counter()
            _, bound = maxcut_sdp(graph, tol=1e-7)
            ipm = (f"{bound:.2f}", f"{time.perf_counter() - start:.2f}")
        start = time.perf_counter()
        low = mixing_method(graph, max_sweeps=300)
        elapsed = time.perf_counter() - start
        print(f"{n:>5}{ipm[0]:>12}{ipm[1]:>8}{low.objective:>11.2f}"
              f"{low.upper_bound:>11.2f}{elapsed:>8.2f}")


def theta_section() -> None:
    print("\n== Lovasz theta and the sandwich theorem ==")
    print(f"{'graph':<14}{'alpha':>6}{'theta_':>9}{'theta':>9}")
    pentagon = cycle_graph(5)
    cases = [("C5", pentagon), ("C7", cycle_graph(7)), ("Petersen", petersen_graph()),
             ("Paley 13", paley_graph(13)), ("C5 x C5", strong_product(pentagon, pentagon)),
             ("G(20,0.5)", random_graph(20, 0.5, seed=5))]
    for name, graph in cases:
        alpha = len(independence_number(graph))
        tight = lovasz_theta(graph, schrijver=True).value
        print(f"{name:<14}{alpha:>6}{tight:>9.4f}{lovasz_theta(graph).value:>9.4f}")
    print("Pentagon Shannon capacity: alpha(C5 x C5)^(1/2) = theta(C5) = sqrt(5)")


def sos_section() -> None:
    print("\n== Sum-of-squares polynomial optimisation ==")
    camel = {(2, 0): 4.0, (4, 0): -2.1, (6, 0): 1 / 3, (1, 1): 1.0,
             (0, 2): -4.0, (0, 4): 4.0}
    res = minimize_polynomial(camel, 2)
    print(f"six-hump camel: bound {res.lower_bound:.6f} (global minimum -1.031628), "
          f"moment rank {res.moment_rank} (two symmetric minimisers)")
    disc = {(0, 0): 1.0, (2, 0): -1.0, (0, 2): -1.0}
    res = minimize_polynomial({(1, 0): 1.0, (0, 1): 1.0}, 2, constraints=[disc])
    print(f"min x+y on unit disc: {res.lower_bound:.6f} at {np.round(res.minimizer, 4)}")
    motzkin = {(4, 2): 1.0, (2, 4): 1.0, (2, 2): -3.0, (0, 0): 1.0}
    verdict, margin = is_sos(motzkin, 2)
    print(f"Motzkin polynomial is SOS: {verdict} (margin {margin:.4f})")


if __name__ == "__main__":
    begin = time.perf_counter()
    maxcut_section()
    scaling_section()
    theta_section()
    sos_section()
    print(f"\ntotal {time.perf_counter() - begin:.1f} s")

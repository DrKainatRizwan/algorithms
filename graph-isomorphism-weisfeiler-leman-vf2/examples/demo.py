"""Compare WL refinement, VF2 and canonical labelling on several graph families."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph_isomorphism import *


def timed(f, *a):
    t = time.perf_counter()
    r = f(*a)
    return r, (time.perf_counter() - t) * 1000


print("== Hard pairs for Weisfeiler-Leman ==")
pairs = {
    "C6 vs 2xC3": (cycle_graph(6), disjoint_union(cycle_graph(3), cycle_graph(3))),
    "Rook4x4 vs Shrikhande": (rook_graph_4x4(), shrikhande_graph()),
}
for name, (a, b) in pairs.items():
    print(f"{name:24s} 1-WL equal={wl1_equivalent(a, b)}  2-WL equal={wl2_equivalent(a, b)}  "
          f"VF2 iso={find_isomorphism(a, b) is not None}  canon iso={are_isomorphic(a, b)}")

print("\n== Automorphism group sizes (canonical search vs VF2 enumeration) ==")
for name, g in [("Petersen", petersen_graph()), ("Cube Q3", hypercube_graph(3)),
                ("K7", complete_graph(7)), ("Shrikhande", shrikhande_graph()),
                ("Rook4x4", rook_graph_4x4())]:
    r, t1 = timed(canonical_form, g)
    c, t2 = timed(count_isomorphisms, g, g)
    print(f"{name:11s} |Aut|={r.aut_size:6d} (canon {t1:7.1f} ms, leaves={r.leaves:3d}) "
          f"VF2 count={c:6d} ({t2:7.1f} ms)")

print("\n== Random relabelled pairs: time per test (ms) ==")
print(f"{'graph':22s} {'WL1':>8s} {'VF2':>8s} {'canon':>8s}  agree")
for n, d, seed in [(20, 3, 1), (40, 3, 2), (60, 4, 3), (80, 5, 4)]:
    g = random_regular(n, d, seed)
    h = g.relabel(random_permutation(n, seed + 100))
    w, tw = timed(wl1_equivalent, g, h)
    v, tv = timed(find_isomorphism, g, h)
    c, tc = timed(are_isomorphic, g, h)
    print(f"{f'{d}-regular n={n}':22s} {tw:8.2f} {tv:8.2f} {tc:8.2f}  {w and v is not None and c}")

print("\n== Induced subgraph search in Petersen ==")
for name, p in [("C5", cycle_graph(5)), ("P4", path_graph(4)), ("K3", complete_graph(3))]:
    print(name, find_induced_subgraph(petersen_graph(), p))

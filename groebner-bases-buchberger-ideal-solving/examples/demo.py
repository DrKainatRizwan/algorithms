"""Demonstration of the groebner_basis package."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from groebner_basis import (
    buchberger, elimination_ideal, groebner_basis, ideal_membership, is_three_colorable,
    parse, quotient_dimension, solve_system,
)


def show(title, polys, names):
    print(f"-- {title}")
    for p in polys:
        print("   ", p.to_string(names))


def main() -> None:
    names = ["x", "y", "z"]
    gens = [parse(s, names) for s in ("x^2 + y^2 + z^2 - 1", "x^2 + z^2 - y", "x - z")]
    show("Lex Groebner basis", groebner_basis(gens, "lex"), names)

    print("membership of a combination:", ideal_membership(parse("(x-z)*(y+1) + (x^2+z^2-y)", names), gens),
          "| of x+y+z:", ideal_membership(parse("x+y+z", names), gens))

    tn = ["t", "x", "y", "z"]
    cubic = [parse(s, tn) for s in ("x - t", "y - t^2", "z - t^3")]
    show("Implicitisation of the twisted cubic", elimination_ideal(cubic, 1), tn)

    sys3 = [parse(s, names) for s in ("x + y + z - 6", "x*y + y*z + z*x - 11", "x*y*z - 6")]
    print("solutions:", quotient_dimension(sys3), "with multiplicity")
    for s in solve_system(sys3):
        print("   ", tuple(round(c.real, 4) for c in s))

    print("-- Criteria benchmark (cyclic-3 and cyclic-4)")
    cyc = [parse(s, names) for s in ("x+y+z", "x*y+y*z+z*x", "x*y*z-1")]
    n4 = ["a", "b", "c", "d"]
    cyc4 = [parse(s, n4) for s in ("a+b+c+d", "a*b+b*c+c*d+d*a", "a*b*c+b*c*d+c*d*a+d*a*b", "a*b*c*d-1")]
    for label, system in (("cyclic-3", cyc), ("cyclic-4", cyc4)):
        for crit in (False, True):
            t0 = time.perf_counter()
            _, st = buchberger(system, "grevlex", crit, return_stats=True)
            dt = (time.perf_counter() - t0) * 1000
            print(f"   {label:9s} criteria={crit!s:5s} pairs={st.pairs_considered:3d} "
                  f"zero-reductions={st.reductions_to_zero:3d} time={dt:7.1f} ms")

    print("-- 3-colourability via Groebner basis")
    k4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    wheel5 = [(i, (i + 1) % 5) for i in range(5)] + [(i, 5) for i in range(5)]
    for name, n, e in (("K4", 4, k4), ("5-cycle", 5, [(i, (i + 1) % 5) for i in range(5)]), ("5-wheel", 6, wheel5)):
        t0 = time.perf_counter()
        r = is_three_colorable(n, e)
        print(f"   {name:8s} 3-colourable={r!s:5s} ({(time.perf_counter()-t0)*1000:.1f} ms)")


if __name__ == "__main__":
    main()

"""Compare NSGA-II and MOEA/D on ZDT1-3 and DTLZ2."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pareto_evolution import (dtlz2, hypervolume, igd, moead, nsga2, spacing, zdt1, zdt2, zdt3)

print(f"{'problem':8} {'algo':8} {'IGD':>9} {'HV':>9} {'HV(true)':>9} {'spacing':>9} {'sec':>6}")
cases = [(zdt1(30), np.array([1.1, 1.1])), (zdt2(), np.array([1.1, 1.1])),
         (zdt3(), np.array([1.1, 1.1])), (dtlz2(), np.array([1.1, 1.1, 1.1]))]
for prob, ref in cases:
    truth = prob.front(150)
    hv_true = hypervolume(truth, ref)
    runs = [("NSGA-II", lambda p=prob, r=ref: nsga2(p, 100, 250, seed=0))]
    div = 99 if prob.n_obj == 2 else 12
    runs.append(("MOEA/D", lambda p=prob, r=ref, d=div: moead(p, d, 250 if p.n_obj == 2 else 100, seed=0)))
    for name, fn in runs:
        t0 = time.time()
        res = fn()
        fr = res.front()
        print(f"{prob.name:8} {name:8} {igd(fr, truth):9.4f} {hypervolume(fr, ref):9.4f} "
              f"{hv_true:9.4f} {spacing(fr):9.4f} {time.time() - t0:6.1f}")

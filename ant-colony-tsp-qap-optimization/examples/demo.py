"""Compare ACO variants on a random TSP and solve a QAP instance."""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from ant_colony import (QAPInstance, QAPMaxMinAntSystem, TSPInstance, compare_tsp,
                        random_search_qap, tsp_local_search)

inst = TSPInstance.random(40, seed=1)
nn = inst.tour_length(inst.nearest_neighbour_tour())
ls = inst.tour_length(tsp_local_search(inst, inst.nearest_neighbour_tour()))
print(f"TSP n=40  nearest-neighbour={nn:.1f}  NN+2opt/Or-opt={ls:.1f}")
for ls_flag in (False, True):
    print(f"-- ACO, local search={ls_flag}")
    res = compare_tsp(inst, iterations=40 if not ls_flag else 5, seeds=(0, 1, 2) if not ls_flag else (0,), use_local_search=ls_flag)
    for k, v in res.items():
        print(f"  {k:5s} mean={v['mean']:.1f} best={v['best']:.1f} time={v['seconds']:.1f}s")

q = QAPInstance.random(16, seed=3)
t0 = time.perf_counter()
r = QAPMaxMinAntSystem(q, n_ants=6, seed=0).run(15)
rnd = random_search_qap(q, 500)
print(f"QAP n=16  random-search(500)={rnd:.0f}  MMAS+swap={r.best_cost:.0f}  "
      f"({time.perf_counter()-t0:.1f}s)")

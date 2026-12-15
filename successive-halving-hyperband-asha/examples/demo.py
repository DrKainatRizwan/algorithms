"""Compare random search, Successive Halving, Hyperband and ASHA."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from hyperband_tuning import (CurveBenchmark, LogisticTask, asha, hyperband, hyperband_brackets,
                              random_search, successive_halving, sync_sha_makespan)


def main() -> None:
    print("Hyperband brackets (R=81, eta=3):", [(n, round(r, 1)) for _, n, r in hyperband_brackets(1, 81, 3)])
    obj = CurveBenchmark(max_budget=81, noise=0.01)
    seeds = range(20)
    rows: dict[str, list[tuple[float, float]]] = {"random search (30)": [], "successive halving (81)": [], "hyperband": []}
    for s in seeds:
        rs = random_search(obj, 30, np.random.default_rng(s))
        sh = successive_halving(obj, 81, 1, 3, np.random.default_rng(s))
        hb = hyperband(obj, 1, 3, np.random.default_rng(s))
        for name, r in zip(rows, (rs, sh, hb)):
            rows[name].append((r.total_cost, r.best().loss - obj.optimum()))
    print(f"\nSynthetic curves, mean over {len(seeds)} seeds (regret = best loss - 0.1)")
    print(f"{'method':26s}{'cost':>10s}{'regret':>10s}")
    for name, v in rows.items():
        c, g = np.mean(v, axis=0)
        print(f"{name:26s}{c:10.0f}{g:10.4f}")

    print("\nParallel scheduling, 8 workers, 81 configs:")
    res, st = asha(obj, 8, 1, 3, np.random.default_rng(0), max_jobs=200)
    sync = sync_sha_makespan(81, 1, 81, 3, 8)
    print(f"  ASHA: {st.jobs} jobs, makespan {st.makespan:.1f}, steady-state utilisation {st.steady_utilisation:.1%}, "
          f"best loss {res.best().loss:.4f} at budget {res.best().budget:.0f}")
    print(f"  synchronous SHA makespan {sync:.1f} for one bracket")

    task = LogisticTask(max_budget=27, seed=0)
    hb = hyperband(task, 1, 3, np.random.default_rng(0))
    b = hb.best()
    print(f"\nLogistic regression task: Hyperband best validation loss {b.loss:.4f} (chance {np.log(2):.4f}), "
          f"{task.epochs_trained} epochs trained vs {hb.n_trials * 27} for full-budget search")
    print("  config:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in b.config.items()})


if __name__ == "__main__":
    main()

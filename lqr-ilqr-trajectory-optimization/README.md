# LQR, iLQR and MPC: Trajectory Optimisation from Scratch

## Overview
A NumPy implementation of optimal-control algorithms: finite-horizon and infinite-horizon LQR (with two independent discrete algebraic Riccati solvers), iterative LQR (iLQR) for nonlinear systems with Levenberg-Marquardt regularisation, backtracking line search and control bounds, and receding-horizon MPC warm-started from iLQR. Test systems are a double integrator, a torque-limited pendulum and a unicycle with soft circular obstacles.

## How it works
- **Riccati recursion:** for `x+ = Ax + Bu` with cost `sum 0.5(x'Qx + u'Ru) + 0.5 x_N'Q_f x_N`, the backward recursion `K_t = (R + B'P_{t+1}B)^-1 B'P_{t+1}A`, `P_t = Q + K'RK + (A-BK)'P_{t+1}(A-BK)` gives the optimal feedback and cost-to-go.
- **DARE solvers:** plain fixed-point iteration and the structure-preserving doubling algorithm (quadratic convergence); the two are cross-checked.
- **iLQR:** linearise dynamics and quadratise cost around the current trajectory, run a backward pass producing a feedforward term `k_t` and feedback gain `K_t` (with `mu` damping on `V_xx`; a failed Cholesky of `Q_uu` raises `mu`), then run a forward line search `u = u_bar + alpha k + K (x - x_bar)` accepting steps by the ratio of actual to predicted reduction. Control limits are enforced by clipping in the rollout.
- **MPC:** at each step re-optimise a short horizon, apply the first control, shift the plan to warm-start the next solve.
- On a linear-quadratic problem iLQR reproduces the Riccati solution exactly in one Newton step, which is used as a test oracle.

## Complexity
- Riccati / iLQR backward pass: O(N (n^3 + n^2 m + m^3)) time, O(N n m) memory for stored gains.
- iLQR iteration: backward pass plus up to ~10 forward rollouts, O(N n^2 m) per line-search trial dominated by Jacobians (O(n) dynamics calls each when finite-differenced).
- Doubling DARE: O(n^3) per iteration, typically < 15 iterations.

## Usage
```python
import numpy as np
from optimal_control import Pendulum, QuadraticCost, ilqr, closed_loop

p = Pendulum(dt=0.05)
cost = QuadraticCost(np.diag([0.1, 0.1]), [[0.01]], np.diag([500., 50.]), np.array([np.pi, 0.]))
U0 = 3.0 * np.sin(np.pi * 0.05 * np.arange(100)).reshape(-1, 1)
res = ilqr(p, cost, np.zeros(2), U0, max_iter=200, u_min=np.array([-8.]), u_max=np.array([8.]))
X, U = closed_loop(p, res.X, res.U, res.K, np.zeros(2))   # execute with feedback
```

## Results
`python examples/demo.py` (total about 8 s):

| Experiment | Result |
|---|---|
| DARE, double integrator | fixed-point 6.06 ms vs doubling 0.43 ms, solutions differ by 7.8e-11 |
| iLQR vs finite-horizon LQR | cost 29.77925100 vs 29.77925100, 2 iterations |
| Pendulum swing-up, `|u| <= 8` | cost 2406.8 -> 41.10 in 30 iterations; final angle 3.1360 rad, peak torque 8.00 |
| Final angle error under noise (sigma 0.02) | open-loop replay 4.49 rad, iLQR feedback 0.038 rad, MPC 0.037 rad |
| Unicycle around obstacle | 16 iterations, min clearance 0.594 (radius 0.6, soft), goal error 0.003 |

Run the tests with `python -m pytest -q` (17 tests).

## References
- Anderson & Moore, *Optimal Control: Linear Quadratic Methods*, 1990.
- Li & Todorov, "Iterative Linear Quadratic Regulator Design for Nonlinear Biological Movement Systems", ICINCO 2004.
- Tassa, Mansard & Todorov, "Control-Limited Differential Dynamic Programming", ICRA 2014.
- Mayne & Jacobson, *Differential Dynamic Programming*, 1970.
- Chu, Lin & Chiang, "Structure-preserving algorithms for periodic discrete-time algebraic Riccati equations", 2004.

---

**Author:** Dr. Kainat Rizwan

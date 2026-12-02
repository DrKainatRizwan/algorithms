"""Demo: Riccati solvers, iLQR swing-up, obstacle avoidance and MPC under disturbance."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimal_control import (CircleObstacle, DoubleIntegrator, Pendulum, QuadraticCost, Unicycle,
                             closed_loop, dare_doubling, dare_iteration, finite_horizon_lqr, ilqr,
                             lqr_gain, run_mpc, spectral_radius)


def section(t):
    print(f"\n== {t} ==")


section("1. Riccati solvers on a double integrator")
s = DoubleIntegrator(0.1)
Q, R = np.diag([1.0, 0.1]), np.eye(1)
t0 = time.perf_counter(); Pi = dare_iteration(s.A, s.B, Q, R); ti = time.perf_counter() - t0
t0 = time.perf_counter(); Pd = dare_doubling(s.A, s.B, Q, R); td = time.perf_counter() - t0
K, _ = lqr_gain(s.A, s.B, Q, R)
print(f"max |P_iter - P_doubling| = {np.max(np.abs(Pi - Pd)):.2e}")
print(f"fixed-point {ti*1e3:.2f} ms, doubling {td*1e3:.2f} ms; gain K = {K.round(4)}")
print(f"closed-loop spectral radius = {spectral_radius(s.A - s.B @ K):.4f}")

section("2. iLQR equals LQR on a linear-quadratic problem")
N = 40
Qf = np.diag([10.0, 1.0])
cost = QuadraticCost(Q, R, Qf, np.zeros(2))
x0 = np.array([2.0, 0.0])
res = ilqr(s, cost, x0, np.zeros((N, 1)))
_, P = finite_horizon_lqr(s.A, s.B, Q, R, Qf, N)
print(f"iLQR cost {res.cost:.8f} vs Riccati {0.5 * x0 @ P[0] @ x0:.8f} in {res.iterations} iterations")

section("3. Torque-limited pendulum swing-up (|u| <= 8)")
p = Pendulum(dt=0.05)
N = 100
pc = QuadraticCost(np.diag([0.1, 0.1]), np.array([[0.01]]), np.diag([500.0, 50.0]), np.array([np.pi, 0.0]))
U0 = 3.0 * np.sin(np.pi * 0.05 * np.arange(N)).reshape(-1, 1)
t0 = time.perf_counter()
sw = ilqr(p, pc, np.zeros(2), U0, max_iter=200, u_min=np.array([-8.0]), u_max=np.array([8.0]))
print(f"initial cost {sw.cost_history[0]:.1f} -> {sw.cost:.2f} in {sw.iterations} iterations "
      f"({time.perf_counter() - t0:.2f} s)")
print(f"final angle {sw.X[-1, 0]:.4f} rad (target {np.pi:.4f}), final velocity {sw.X[-1, 1]:.4f}, "
      f"peak |u| = {np.abs(sw.U).max():.2f}")

section("4. Open-loop replay vs iLQR feedback vs MPC under process noise")
rng = np.random.default_rng(3)
errs = {"open-loop": [], "iLQR feedback": [], "MPC": []}
free = ilqr(p, pc, np.zeros(2), 0.5 * np.random.default_rng(1).standard_normal((N, 1)), max_iter=150)
for trial in range(4):
    noise = rng.normal(0, 0.02, (N, 2))
    Xo, _ = closed_loop(p, free.X, free.U, np.zeros_like(free.K), np.zeros(2), noise)
    Xf, _ = closed_loop(p, free.X, free.U, free.K, np.zeros(2), noise)
    errs["open-loop"].append(abs(Xo[-1, 0] - np.pi))
    errs["iLQR feedback"].append(abs(Xf[-1, 0] - np.pi))
    mp = run_mpc(p, pc, np.zeros(2), free.U[:25], steps=N, horizon=25, noise=noise, inner_iters=3)
    errs["MPC"].append(abs(mp.X[-1, 0] - np.pi))
for name, e in errs.items():
    print(f"{name:14s} mean |final angle error| = {np.mean(e):.4f} rad (max {np.max(e):.4f})")

section("5. Unicycle navigation around an obstacle")
u = Unicycle(0.1)
goal = np.array([4.0, 0.0, 0.0])
obs = CircleObstacle(np.array([2.0, 0.05]), 0.6, weight=400.0)
uc = QuadraticCost(np.diag([0.1, 0.1, 0.01]), 0.05 * np.eye(2), np.diag([100, 100, 10.0]), goal, [obs])
N = 60
U0 = np.tile([1.0, 0.0], (N, 1)); U0[:, 1] += 0.2 * np.sin(np.linspace(0, 3, N))
r = ilqr(u, uc, np.zeros(3), U0, max_iter=100)
d = np.linalg.norm(r.X[:, :2] - obs.center, axis=1)
print(f"{r.iterations} iterations, cost {r.cost_history[0]:.1f} -> {r.cost:.2f}")
print(f"min distance to obstacle centre {d.min():.3f} (radius {obs.radius}), "
      f"final position error {np.linalg.norm(r.X[-1, :2] - goal[:2]):.3f}")

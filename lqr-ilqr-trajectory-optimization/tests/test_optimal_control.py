import numpy as np
import pytest

from optimal_control import (CircleObstacle, DoubleIntegrator, LinearSystem, Pendulum,
                             QuadraticCost, Unicycle, c2d, closed_loop, dare_doubling,
                             dare_iteration, finite_horizon_lqr, ilqr, is_controllable,
                             lqr_cost, lqr_gain, matrix_exponential, run_mpc, spectral_radius)


def test_matrix_exponential_rotation():
    th = 0.7
    M = th * np.array([[0.0, -1.0], [1.0, 0.0]])
    E = matrix_exponential(M)
    assert np.allclose(E, [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], atol=1e-12)


def test_c2d_matches_double_integrator():
    dt = 0.2
    Ad, Bd = c2d(np.array([[0, 1.0], [0, 0]]), np.array([[0.0], [1.0]]), dt)
    sysd = DoubleIntegrator(dt)
    assert np.allclose(Ad, sysd.A) and np.allclose(Bd, sysd.B)


def test_dare_solvers_agree_and_satisfy_equation():
    sysd = DoubleIntegrator(0.1)
    Q, R = np.diag([1.0, 0.1]), np.array([[0.5]])
    P1 = dare_iteration(sysd.A, sysd.B, Q, R)
    P2 = dare_doubling(sysd.A, sysd.B, Q, R)
    assert np.allclose(P1, P2, atol=1e-8)
    A, B = sysd.A, sysd.B
    resid = Q + A.T @ P2 @ A - A.T @ P2 @ B @ np.linalg.solve(R + B.T @ P2 @ B, B.T @ P2 @ A) - P2
    assert np.max(np.abs(resid)) < 1e-8


def test_lqr_stabilises_unstable_system():
    A = np.array([[1.2, 0.3], [0.0, 1.1]])
    B = np.array([[0.0], [1.0]])
    assert spectral_radius(A) > 1 and is_controllable(A, B)
    K, _ = lqr_gain(A, B, np.eye(2), np.eye(1))
    assert spectral_radius(A - B @ K) < 1


def test_uncontrollable_detected():
    assert not is_controllable(np.eye(2), np.array([[1.0], [0.0]]))


def test_finite_horizon_converges_to_infinite():
    sysd = DoubleIntegrator(0.1)
    Q, R = np.eye(2), np.eye(1)
    K, P = finite_horizon_lqr(sysd.A, sysd.B, Q, R, Q, 400)
    Kinf, Pinf = lqr_gain(sysd.A, sysd.B, Q, R)
    assert np.allclose(K[0], Kinf, atol=1e-6) and np.allclose(P[0], Pinf, atol=1e-6)


def test_riccati_cost_to_go_matches_simulation():
    sysd = DoubleIntegrator(0.1)
    Q, R, Qf = np.diag([2.0, 1.0]), np.eye(1), np.diag([5.0, 5.0])
    N = 30
    K, P = finite_horizon_lqr(sysd.A, sysd.B, Q, R, Qf, N)
    x0 = np.array([1.0, -0.5])
    x, total = x0.copy(), 0.0
    for t in range(N):
        u = -K[t] @ x
        total += 0.5 * (x @ Q @ x + u @ R @ u)
        x = sysd.step(x, u)
    total += 0.5 * x @ Qf @ x
    assert total == pytest.approx(0.5 * x0 @ P[0] @ x0, rel=1e-10)


def test_lqr_cost_matches_value_function():
    sysd = DoubleIntegrator(0.1)
    Q, R = np.eye(2), np.eye(1)
    K, P = lqr_gain(sysd.A, sysd.B, Q, R)
    x0 = np.array([1.0, 1.0])
    assert lqr_cost(sysd.A, sysd.B, Q, R, K, x0, 2000) == pytest.approx(0.5 * x0 @ P @ x0, rel=1e-6)


def test_finite_difference_jacobian_matches_analytic_unicycle():
    s = Unicycle(0.1)
    x, u = np.array([0.3, -0.2, 0.8]), np.array([1.2, 0.3])
    A, B = s.jacobians(x, u)
    An, Bn = super(Unicycle, s).jacobians(x, u)
    assert np.allclose(A, An, atol=1e-7) and np.allclose(B, Bn, atol=1e-7)


def test_pendulum_energy_conserved_without_damping_or_torque():
    p = Pendulum(dt=0.01, damping=0.0)
    x = np.array([1.0, 0.0])
    e0 = p.energy(x)
    for _ in range(500):
        x = p.step(x, np.zeros(1))
    assert abs(p.energy(x) - e0) < 1e-6


def test_ilqr_recovers_lqr_on_linear_problem():
    sysd = DoubleIntegrator(0.1)
    Q, R, Qf = np.diag([1.0, 0.2]), np.eye(1), np.diag([10.0, 1.0])
    N = 40
    cost = QuadraticCost(Q, R, Qf, np.zeros(2))
    x0 = np.array([2.0, 0.0])
    res = ilqr(sysd, cost, x0, np.zeros((N, 1)), max_iter=20)
    K, P = finite_horizon_lqr(sysd.A, sysd.B, Q, R, Qf, N)
    assert res.cost == pytest.approx(0.5 * x0 @ P[0] @ x0, rel=1e-8)
    assert np.allclose(res.K[0], -K[0], atol=1e-6)
    assert res.iterations <= 4


def test_ilqr_cost_monotone_on_pendulum():
    p = Pendulum(dt=0.05)
    N = 60
    cost = QuadraticCost(np.diag([1.0, 0.1]), np.array([[0.01]]), np.diag([100.0, 10.0]),
                         np.array([np.pi, 0.0]))
    rng = np.random.default_rng(0)
    res = ilqr(p, cost, np.zeros(2), 0.1 * rng.standard_normal((N, 1)), max_iter=40)
    assert all(b <= a + 1e-12 for a, b in zip(res.cost_history, res.cost_history[1:]))
    assert res.cost_history[-1] < res.cost_history[0]


def test_ilqr_swings_up_pendulum_with_torque_limits():
    p = Pendulum(dt=0.05)
    N = 100
    cost = QuadraticCost(np.diag([0.1, 0.1]), np.array([[0.01]]), np.diag([500.0, 50.0]),
                         np.array([np.pi, 0.0]))
    U0 = 3.0 * np.sin(np.pi * 0.05 * np.arange(N)).reshape(-1, 1)
    res = ilqr(p, cost, np.zeros(2), U0, max_iter=200, u_min=np.array([-8.0]), u_max=np.array([8.0]))
    assert np.max(np.abs(res.U)) <= 8.0 + 1e-12
    assert abs(res.X[-1, 0] - np.pi) < 0.1 and abs(res.X[-1, 1]) < 0.5


def test_unicycle_avoids_obstacle_and_reaches_goal():
    s = Unicycle(0.1)
    goal = np.array([4.0, 0.0, 0.0])
    obs = CircleObstacle(np.array([2.0, 0.05]), 0.6, weight=400.0)
    cost = QuadraticCost(np.diag([0.1, 0.1, 0.01]), 0.05 * np.eye(2), np.diag([100, 100, 10.0]),
                         goal, [obs])
    N = 60
    U0 = np.tile([1.0, 0.0], (N, 1))
    U0[:, 1] += 0.2 * np.sin(np.linspace(0, 3, N))
    res = ilqr(s, cost, np.zeros(3), U0, max_iter=100)
    d = np.linalg.norm(res.X[:, :2] - obs.center, axis=1)
    assert d.min() > 0.5
    assert np.linalg.norm(res.X[-1, :2] - goal[:2]) < 0.3


def test_feedback_beats_open_loop_under_disturbance():
    p = Pendulum(dt=0.05)
    N = 80
    cost = QuadraticCost(np.diag([0.1, 0.1]), np.array([[0.01]]), np.diag([500.0, 50.0]),
                         np.array([np.pi, 0.0]))
    rng = np.random.default_rng(1)
    res = ilqr(p, cost, np.zeros(2), 0.5 * rng.standard_normal((N, 1)), max_iter=150)
    noise = np.random.default_rng(7).normal(0, 0.01, (N, 2))
    Xf, _ = closed_loop(p, res.X, res.U, res.K, np.zeros(2), noise)
    Xo, _ = closed_loop(p, res.X, res.U, np.zeros_like(res.K), np.zeros(2), noise)
    err_f = abs(Xf[-1, 0] - np.pi)
    err_o = abs(Xo[-1, 0] - np.pi)
    assert err_f < err_o


def test_mpc_holds_pendulum_upright_from_perturbation():
    p = Pendulum(dt=0.05)
    cost = QuadraticCost(np.diag([10.0, 1.0]), np.array([[0.05]]), np.diag([50.0, 5.0]),
                         np.array([np.pi, 0.0]))
    x0 = np.array([np.pi - 0.4, 0.0])
    res = run_mpc(p, cost, x0, np.zeros((20, 1)), steps=60, horizon=20)
    assert abs(res.X[-1, 0] - np.pi) < 0.05


def test_obstacle_penalty_gradient_matches_finite_difference():
    o = CircleObstacle(np.array([0.0, 0.0]), 1.0, weight=10.0)
    x = np.array([0.4, 0.3, 0.1])
    _, g, _ = o.penalty(x)
    num = np.zeros(3)
    for i in range(3):
        d = np.zeros(3)
        d[i] = 1e-6
        num[i] = (o.penalty(x + d)[0] - o.penalty(x - d)[0]) / 2e-6
    assert np.allclose(g, num, atol=1e-5)
    assert o.penalty(np.array([2.0, 0.0, 0.0]))[0] == 0.0

"""Benchmark POMDPs built from their verbal descriptions."""

from __future__ import annotations

import numpy as np

from .model import POMDP


def tiger(gamma: float = 0.95, accuracy: float = 0.85) -> POMDP:
    """The two-door tiger problem of Kaelbling, Littman and Cassandra."""
    reset = np.full((2, 2), 0.5)
    T = np.stack([np.eye(2), reset, reset])
    listen = np.array([[accuracy, 1 - accuracy], [1 - accuracy, accuracy]])
    Z = np.stack([listen, reset, reset])
    R = np.array([[-1.0, -100.0, 10.0], [-1.0, 10.0, -100.0]])
    return POMDP(T, Z, R, gamma, np.array([0.5, 0.5]), name="tiger",
                 action_names=["listen", "open-left", "open-right"])


def machine_maintenance(gamma: float = 0.95) -> POMDP:
    """A deteriorating machine: run it, inspect it, or replace it.

    States are good, worn and broken. Running yields product quality as a weak
    signal; inspecting costs money but reveals the condition reliably.
    """
    wear = np.array([[0.85, 0.12, 0.03], [0.0, 0.80, 0.20], [0.0, 0.0, 1.0]])
    fresh = np.tile([1.0, 0.0, 0.0], (3, 1))
    T = np.stack([wear, np.eye(3), fresh])
    # observations: 0 = good signal, 1 = bad signal
    run_obs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    inspect_obs = np.array([[0.98, 0.02], [0.15, 0.85], [0.01, 0.99]])
    blank = np.tile([1.0, 0.0], (3, 1))
    Z = np.stack([run_obs, inspect_obs, blank])
    R = np.array([[10.0, -1.0, -15.0], [6.0, -1.0, -15.0], [-5.0, -1.0, -15.0]])
    return POMDP(T, Z, R, gamma, np.array([1.0, 0.0, 0.0]), name="maintenance",
                 action_names=["run", "inspect", "replace"])


def hallway(length: int = 7, slip: float = 0.1, noise: float = 0.1,
            gamma: float = 0.95) -> POMDP:
    """A corridor with aliased cells and a goal that the agent must declare.

    The only informative observation is a landmark at the left end; all other
    cells look alike up to sensor noise. Declaring on the goal cell pays +10,
    elsewhere it costs -10, and either way the episode ends.
    """
    if length < 3:
        raise ValueError("length must be at least 3")
    goal, done, n = length - 2, length, length + 1
    T = np.zeros((3, n, n))
    for a, delta in enumerate((-1, 1)):
        for s in range(length):
            target = min(max(s + delta, 0), length - 1)
            T[a, s, target] += 1 - slip
            T[a, s, s] += slip
    T[2, :, done] = 1.0
    T[:2, done, done] = 1.0
    Z = np.zeros((3, n, 2))
    for s in range(n):
        p_landmark = 1 - noise if s == 0 else noise
        Z[:, s] = [1 - p_landmark, p_landmark]
    R = np.zeros((n, 3))
    R[:length, :2] = -0.2
    R[:length, 2] = -10.0
    R[goal, 2] = 10.0
    b0 = np.append(np.full(length, 1.0 / length), 0.0)
    terminal = np.zeros(n, dtype=bool)
    terminal[done] = True
    return POMDP(T, Z, R, gamma, b0, terminal, name="hallway",
                 action_names=["left", "right", "declare"])


def rock_sample(size: int = 4, rocks: tuple[tuple[int, int], ...] = ((0, 3), (2, 2), (3, 0)),
                half_distance: float = 2.0, gamma: float = 0.95) -> POMDP:
    """RockSample of Smith and Simmons: a rover deciding which rocks to sample.

    The rover knows its position but not rock quality. ``check i`` returns a
    reading whose accuracy decays with distance; driving off the east edge
    pays +10 and ends the episode.
    """
    k = len(rocks)
    n_masks = 1 << k
    n = size * size * n_masks + 1
    done = n - 1
    moves = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # north, east, south, west
    n_a = 5 + k
    T = np.zeros((n_a, n, n))
    Z = np.zeros((n_a, n, 2))
    Z[:, :, 0] = 1.0
    R = np.zeros((n, n_a))

    def index(x: int, y: int, mask: int) -> int:
        return (y * size + x) * n_masks + mask

    for y in range(size):
        for x in range(size):
            for mask in range(n_masks):
                s = index(x, y, mask)
                for a, (dx, dy) in enumerate(moves):
                    if x + dx >= size:
                        T[a, s, done] = 1.0
                        R[s, a] = 10.0
                        continue
                    nx = max(x + dx, 0)
                    ny = min(max(y + dy, 0), size - 1)
                    T[a, s, index(nx, ny, mask)] = 1.0
                here = rocks.index((x, y)) if (x, y) in rocks else None
                if here is None:
                    T[4, s, s] = 1.0
                    R[s, 4] = -10.0
                else:
                    good = (mask >> here) & 1
                    T[4, s, index(x, y, mask & ~(1 << here))] = 1.0
                    R[s, 4] = 10.0 if good else -10.0
                for i, (rx, ry) in enumerate(rocks):
                    T[5 + i, s, s] = 1.0
                    dist = float(np.hypot(x - rx, y - ry))
                    acc = 0.5 * (1.0 + 2.0 ** (-dist / half_distance))
                    good = (mask >> i) & 1
                    Z[5 + i, s] = [1 - acc, acc] if good else [acc, 1 - acc]
    T[:, done, done] = 1.0
    b0 = np.zeros(n)
    for mask in range(n_masks):
        b0[index(0, size // 2, mask)] = 1.0 / n_masks
    terminal = np.zeros(n, dtype=bool)
    terminal[done] = True
    names = ["north", "east", "south", "west", "sample"] + [f"check{i}" for i in range(k)]
    return POMDP(T, Z, R, gamma, b0, terminal, name="rocksample", action_names=names)


def random_pomdp(n_states: int = 3, n_actions: int = 2, n_obs: int = 2,
                 gamma: float = 0.9, seed: int = 0) -> POMDP:
    """A dense random instance for cross-checking solvers."""
    rng = np.random.default_rng(seed)
    T = rng.dirichlet(np.ones(n_states), size=(n_actions, n_states))
    Z = rng.dirichlet(np.ones(n_obs), size=(n_actions, n_states))
    R = rng.uniform(-1.0, 1.0, size=(n_states, n_actions))
    return POMDP(T, Z, R, gamma, np.full(n_states, 1.0 / n_states), name="random")

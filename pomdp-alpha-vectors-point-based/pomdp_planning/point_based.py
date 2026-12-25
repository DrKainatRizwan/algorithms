"""Point-based value iteration: PBVI, Perseus and HSVI.

All three keep a lower bound made of alpha vectors and improve it only at
selected reachable beliefs, avoiding the exponential growth of exact backups.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bounds import SawtoothBound, blind_policy_vectors
from .exact import AlphaSet, projections, undominated
from .model import POMDP


def _all_projections(model: POMDP, alphas: AlphaSet) -> list[np.ndarray]:
    return [projections(model, alphas.vectors, a) for a in range(model.n_actions)]


def _backup_from(model: POMDP, proj: list[np.ndarray], b: np.ndarray
                 ) -> tuple[np.ndarray, int]:
    best_value, best_vec, best_a = -np.inf, None, 0
    obs = np.arange(model.n_obs)
    for a in range(model.n_actions):
        choice = np.argmax(proj[a] @ b, axis=1)
        vec = model.R[:, a] + proj[a][obs, choice].sum(axis=0)
        value = float(vec @ b)
        if value > best_value:
            best_value, best_vec, best_a = value, vec, a
    assert best_vec is not None
    return best_vec, best_a


def backup(model: POMDP, alphas: AlphaSet, b: np.ndarray) -> tuple[np.ndarray, int]:
    """Point-based Bellman backup: the best new vector at belief ``b``.

    Costs ``O(|A| |O| |Gamma| |S|^2)`` with dense matrices.
    """
    return _backup_from(model, _all_projections(model, alphas), b)


def _merge(old: AlphaSet, vectors: list[np.ndarray], actions: list[int]) -> AlphaSet:
    """Union of the old set and new vectors, minus pointwise-dominated ones.

    Never discarding a vector that is merely unused at the sampled beliefs keeps
    the bound uniformly improvable (``V <= HV``), which guarantees that the
    greedy policy earns at least ``V``. Dropping such vectors can strand plans
    whose later steps are no longer represented.
    """
    V = np.vstack([old.vectors, *vectors])
    acts = np.concatenate([old.actions, np.array(actions, dtype=int)])
    keep = undominated(V, 1e-9)
    return AlphaSet(V[keep], acts[keep])


def expand_beliefs(model: POMDP, beliefs: np.ndarray, rng: np.random.Generator,
                   max_size: int) -> np.ndarray:
    """PBVI expansion: for each point, add its most novel simulated successor."""
    pool = list(beliefs)
    for b in beliefs:
        if len(pool) >= max_size:
            break
        s = model.sample_state(b, rng)
        best, best_dist = None, 1e-6
        for a in range(model.n_actions):
            _, o, _ = model.step(s, a, rng)
            succ = model.update(b, a, o)
            dist = float(np.min(np.abs(np.array(pool) - succ).sum(axis=1)))
            if dist > best_dist:
                best, best_dist = succ, dist
        if best is not None:
            pool.append(best)
    return np.array(pool)


def pbvi(model: POMDP, expansions: int = 6, backups: int = 30, max_beliefs: int = 200,
         seed: int = 0) -> tuple[AlphaSet, np.ndarray]:
    """Point-based value iteration (Pineau, Gordon and Thrun, 2003).

    Returns the vector set and the belief points it was optimised on.
    """
    rng = np.random.default_rng(seed)
    alphas = blind_policy_vectors(model)
    beliefs = model.b0[None, :].copy()
    for _ in range(expansions):
        beliefs = expand_beliefs(model, beliefs, rng, max_beliefs)
        for _ in range(backups):
            proj = _all_projections(model, alphas)
            results = [_backup_from(model, proj, b) for b in beliefs]
            new = _merge(alphas, [v for v, _ in results], [a for _, a in results])
            change = np.max(np.abs((beliefs @ new.vectors.T).max(axis=1)
                                   - (beliefs @ alphas.vectors.T).max(axis=1)))
            alphas = new
            if change < 1e-6:
                break
    return alphas, beliefs


class FiniteStateController:
    """Deterministic policy graph obtained by one-step lookahead on a vector set.

    Starting at ``b0``, each node is the backup of ``alphas`` at some belief:
    it takes that backup's action and, after observing ``o``, moves to the node
    for the posterior belief. Beliefs with identical backed-up vectors share a
    node. Point-based vector sets need not contain every successor plan they
    were built from, so looking ahead is more faithful than linking the stored
    vectors to each other. The controller's value is exactly computable (to the
    iteration tolerance) and achievable, hence a lower bound on the optimum.
    """

    def __init__(self, model: POMDP, alphas: AlphaSet, max_nodes: int = 500) -> None:
        self.model = model
        proj = _all_projections(model, alphas)
        ids: dict[bytes, int] = {}
        vectors: list[np.ndarray] = []
        actions: list[int] = []
        queue: list[np.ndarray] = []

        def node_for(b: np.ndarray) -> int:
            vec, a = _backup_from(model, proj, b)
            key = np.round(vec, 6).tobytes() + bytes([a])
            if key in ids:
                return ids[key]
            if len(vectors) >= max_nodes:
                return int(np.argmax(np.array(vectors) @ b))
            ids[key] = len(vectors)
            vectors.append(vec)
            actions.append(a)
            queue.append(b)
            return ids[key]

        node_for(model.b0)
        edges: list[list[int]] = []
        while len(edges) < len(queue):  # breadth-first over discovered nodes
            i = len(edges)
            probs, posts = model.successors(queue[i], actions[i])
            edges.append([node_for(posts[o]) if probs[o] > 1e-12 else i
                          for o in range(model.n_obs)])
        self.alphas = AlphaSet(np.array(vectors), np.array(actions))
        self.next_node = np.array(edges)

    def evaluate(self, tol: float = 1e-9) -> np.ndarray:
        """Value ``V[node, state]`` of following the controller."""
        m = self.model
        actions = self.alphas.actions
        rewards = m.R[:, actions].T
        V = np.zeros_like(rewards)
        while True:
            new = rewards.copy()
            for a in np.unique(actions):
                nodes = np.flatnonzero(actions == a)
                # future[n, s'] = sum_o Z(o|a,s') V[next(n,o), s']
                future = np.einsum("so,nos->ns", m.Z[a], V[self.next_node[nodes]])
                new[nodes] += m.gamma * future @ m.T[a].T
            if np.max(np.abs(new - V)) < tol:
                return new
            V = new

    def value(self, b: np.ndarray) -> float:
        """Value at ``b`` when starting from the best node."""
        return float(np.max(self.evaluate() @ b))


def random_beliefs(model: POMDP, size: int, rng: np.random.Generator,
                   depth: int = 40) -> np.ndarray:
    """Beliefs gathered by random exploration from ``b0``."""
    pool = [model.b0]
    while len(pool) < size:
        b = model.b0
        s = model.sample_state(b, rng)
        for _ in range(depth):
            a = int(rng.integers(model.n_actions))
            s, o, _ = model.step(s, a, rng)
            b = model.update(b, a, o)
            pool.append(b)
            if model.terminal[s] or len(pool) >= size:
                break
    return np.array(pool)


def perseus(model: POMDP, n_beliefs: int = 300, sweeps: int = 60, seed: int = 0
            ) -> tuple[AlphaSet, np.ndarray]:
    """Perseus (Spaan and Vlassis, 2005): randomised point-based backups.

    Each sweep backs up random beliefs until every point in the set is at least
    as good as before, so one backup often improves many points. A sweep may
    draw only unhelpful beliefs, so before stopping every point is backed up
    once to confirm that none can still be improved.
    """
    rng = np.random.default_rng(seed)
    beliefs = random_beliefs(model, n_beliefs, rng)
    alphas = blind_policy_vectors(model)
    for _ in range(sweeps):
        old_scores = beliefs @ alphas.vectors.T
        old_values = old_scores.max(axis=1)
        new_values = np.full(len(beliefs), -np.inf)
        proj = _all_projections(model, alphas)
        vectors: list[np.ndarray] = []
        actions: list[int] = []
        todo = np.arange(len(beliefs))
        while todo.size:
            i = int(rng.choice(todo))
            vec, a = _backup_from(model, proj, beliefs[i])
            if vec @ beliefs[i] < old_values[i]:
                vec = alphas.vectors[int(np.argmax(old_scores[i]))]
            else:
                vectors.append(vec)
                actions.append(a)
            new_values = np.maximum(new_values, beliefs @ vec)
            todo = np.flatnonzero(new_values < old_values - 1e-10)
            todo = todo[todo != i]
        if np.max(new_values - old_values) < 1e-5:
            full = [_backup_from(model, proj, b) for b in beliefs]
            gains = [float(v @ b) - old for (v, _), b, old in zip(full, beliefs, old_values)]
            if max(gains) < 1e-5:
                break
            for (vec, a), gain in zip(full, gains):
                if gain >= 1e-5:
                    vectors.append(vec)
                    actions.append(a)
        alphas = _merge(alphas, vectors, actions)
    return alphas, beliefs


@dataclass
class HSVIResult:
    """Bounds produced by heuristic search value iteration."""

    alphas: AlphaSet
    upper: SawtoothBound
    lower_value: float
    upper_value: float
    trials: int
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def gap(self) -> float:
        return self.upper_value - self.lower_value


def hsvi(model: POMDP, epsilon: float = 0.1, max_trials: int = 200,
         max_depth: int = 60) -> HSVIResult:
    """Heuristic search value iteration (Smith and Simmons, 2004, 2005).

    Depth-first trials from ``b0`` follow the action with the highest upper
    bound and the observation with the largest weighted excess uncertainty,
    updating both bounds on the way back. Since both bounds stay valid,
    ``upper - lower`` at ``b0`` certifies how far the policy is from optimal.
    """
    lower = blind_policy_vectors(model)
    upper = SawtoothBound(model)
    history: list[tuple[float, float]] = []

    def q_upper(b: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        out = []
        for a in range(model.n_actions):
            probs, posts = model.successors(b, a)
            values = np.array([upper.value(p) if w > 1e-12 else 0.0
                               for w, p in zip(probs, posts)])
            out.append((float(b @ model.R[:, a] + model.gamma * probs @ values),
                        probs, posts, values))
        return out

    def improve_lower(b: np.ndarray) -> None:
        nonlocal lower
        vec, a = backup(model, lower, b)
        if vec @ b > lower.value(b) + 1e-10:
            keep = ~np.all(lower.vectors <= vec + 1e-12, axis=1)
            lower = AlphaSet(np.vstack([lower.vectors[keep], vec]),
                             np.append(lower.actions[keep], a))

    def update(b: np.ndarray) -> None:
        _, probs, posts, _ = max(q_upper(b), key=lambda q: q[0])
        # Also refresh the siblings a trial would skip; without this, rarely
        # observed branches keep their initial lower bound for a long time.
        for w, post in zip(probs, posts):
            if w > 1e-12:
                improve_lower(post)
        improve_lower(b)
        upper.add(b, max(q[0] for q in q_upper(b)))

    def explore(b: np.ndarray, depth: int) -> None:
        target = epsilon * model.gamma ** (-depth)
        if depth >= max_depth or upper.value(b) - lower.value(b) <= target:
            return
        options = q_upper(b)
        _, probs, posts, values = max(options, key=lambda q: q[0])
        excess = [w * (values[o] - lower.value(posts[o]) - target / model.gamma)
                  if w > 1e-12 else -np.inf for o, w in enumerate(probs)]
        o = int(np.argmax(excess))
        if excess[o] > 0:
            explore(posts[o], depth + 1)
        update(b)

    trials = 0
    while trials < max_trials:
        lo, hi = lower.value(model.b0), upper.value(model.b0)
        history.append((lo, hi))
        if hi - lo <= epsilon:
            break
        explore(model.b0, 0)
        update(model.b0)
        trials += 1
    return HSVIResult(lower, upper, lower.value(model.b0), upper.value(model.b0),
                      trials, history)

import itertools
from collections import deque

import numpy as np
import pytest

from decision_diagrams import (
    ZDD,
    dining_philosophers,
    grid_graph,
    mod_counter,
    peterson,
    simple_paths,
)
from decision_diagrams.zdd import EMPTY


def random_family(rng: np.random.Generator) -> set[frozenset[int]]:
    return {
        frozenset(np.flatnonzero(rng.random(6) < 0.4).tolist()) for _ in range(12)
    }


def test_zdd_set_algebra_matches_python_sets():
    rng = np.random.default_rng(4)
    for _ in range(25):
        a, b = random_family(rng), random_family(rng)
        z = ZDD(6)
        za, zb = z.from_sets(list(a)), z.from_sets(list(b))
        for op, expected in (
            (z.union, a | b),
            (z.intersection, a & b),
            (z.difference, a - b),
            (z.join, {x | y for x in a for y in b}),
        ):
            result = op(za, zb)
            assert set(z.iter_sets(result)) == expected
            assert z.count(result) == len(expected)


def test_zdd_best_member():
    rng = np.random.default_rng(5)
    family = random_family(rng)
    weights = rng.normal(size=6)
    z = ZDD(6)
    value, chosen = z.best(z.from_sets(list(family)), weights)
    assert value == pytest.approx(max(sum(weights[i] for i in s) for s in family))
    assert frozenset(chosen) in family


@pytest.mark.parametrize("side,paths", [(2, 2), (3, 12), (4, 184), (5, 8512), (6, 1262816)])
def test_grid_path_counts_match_known_sequence(side, paths):
    z, root = simple_paths(grid_graph(side), (0, 0), (side - 1, side - 1))
    assert z.count(root) == paths


def brute_paths(edges, s, t) -> set[frozenset[int]]:
    adjacency: dict = {}
    for i, (u, v) in enumerate(edges):
        adjacency.setdefault(u, []).append((v, i))
        adjacency.setdefault(v, []).append((u, i))
    found = set()

    def walk(u, visited, used):
        if u == t:
            found.add(frozenset(used))
            return
        for v, i in adjacency.get(u, []):
            if v not in visited:
                walk(v, visited | {v}, used + [i])

    walk(s, {s}, [])
    return found


def test_simple_paths_on_random_graphs():
    rng = np.random.default_rng(6)
    pairs = list(itertools.combinations(range(7), 2))
    for _ in range(40):
        chosen = rng.choice(len(pairs), size=int(rng.integers(3, 14)), replace=False)
        edges = [pairs[i] for i in chosen]
        z, root = simple_paths(edges, 0, 6)
        expected = brute_paths(edges, 0, 6)
        assert set(z.iter_sets(root)) == expected
        assert (root == EMPTY) == (not expected)


def explicit_search(initial, successors):
    distance = {initial: 0}
    queue = deque([initial])
    while queue:
        state = queue.popleft()
        for nxt in successors(state):
            if nxt not in distance:
                distance[nxt] = distance[state] + 1
                queue.append(nxt)
    return distance


def symbolic_successors(system):
    def successors(state):
        image = system.image(system.state(state))
        cur = [v for group in system.current for v in group]
        return [system.decode(m) for m in system.bdd.iter_sat(image, cur)]

    return successors


@pytest.mark.parametrize("left_handed", [False, True])
def test_philosophers_reachability_matches_explicit_search(left_handed):
    system = dining_philosophers(4, left_handed)
    explored = explicit_search((0,) * 4, symbolic_successors(system))
    result = system.reachable()
    assert result.states == len(explored)
    assert result.depth == max(explored.values())
    for state in explored:
        # No two neighbours may hold the shared fork simultaneously.
        assert not any(state[i] == 2 and state[(i + 1) % 4] == 2 for i in range(4))


def test_deadlock_trace_and_left_handed_fix():
    system = dining_philosophers(5)
    trace = system.counterexample(system.deadlocks())
    assert trace is not None
    assert trace[0] == (0,) * 5 and trace[-1] == (1,) * 5
    assert len(trace) == 6
    fixed = dining_philosophers(5, left_handed_last=True)
    assert fixed.counterexample(fixed.deadlocks()) is None


def test_peterson_safety_and_faulty_variant():
    good = peterson()
    both = good.bdd.and_(good.equals(0, 3), good.equals(1, 3))
    assert good.counterexample(both) is None
    bad = peterson(faulty=True)
    violation = bad.bdd.and_(bad.equals(0, 3), bad.equals(1, 3))
    trace = bad.counterexample(violation)
    assert trace is not None and trace[-1][:2] == (3, 3)
    step = symbolic_successors(bad)
    assert all(b in step(a) for a, b in zip(trace, trace[1:]))


def test_mod_counter_depth_and_preimage():
    system = mod_counter(11)
    result = system.reachable()
    assert (result.states, result.depth) == (11, 10)
    assert system.preimage(system.state((0,))) == system.state((10,))

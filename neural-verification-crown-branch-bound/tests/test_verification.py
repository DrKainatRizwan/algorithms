import numpy as np
import pytest

from relu_verifier import (Network, Spec, exact_minimum, pgd_attack, robustness_specs,
                           solve_lp, verify, verify_input_split, verify_robustness)

SPEC = Spec(np.array([1.0, -1.0]))


def problem(seed):
    net = Network.random((2, 6, 6, 2), seed)
    return net, -np.ones(2) * 0.6, np.ones(2) * 0.6


def shifted(net, lo, hi, offset):
    """Specification whose true minimum equals ``offset``."""
    minimum = exact_minimum(net, SPEC, lo, hi)[0]
    return Spec(SPEC.c, offset - minimum)


def test_simplex_matches_vertex_enumeration():
    rng = np.random.default_rng(0)
    for _ in range(40):
        c, A = rng.normal(size=2), rng.normal(size=(3, 2))
        b = rng.uniform(-0.5, 1.0, 3)
        G = np.vstack([A, np.eye(2), -np.eye(2)])
        h = np.concatenate([b, np.ones(4)])
        vertices = []
        for i in range(7):
            for j in range(i + 1, 7):
                M = G[[i, j]]
                if abs(np.linalg.det(M)) > 1e-9:
                    v = np.linalg.solve(M, h[[i, j]])
                    if np.all(G @ v <= h + 1e-9):
                        vertices.append(c @ v)
        result = solve_lp(c, A, b, -np.ones(2), np.ones(2))
        if vertices:
            assert result.value == pytest.approx(min(vertices), abs=1e-7)
        else:
            assert result.status == "infeasible"


@pytest.mark.parametrize("seed", range(4))
def test_exact_minimum_matches_dense_grid(seed):
    net, lo, hi = problem(seed)
    minimum, x, _ = exact_minimum(net, SPEC, lo, hi)
    axis = np.linspace(-0.6, 0.6, 401)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    sampled = (net.forward(grid) @ SPEC.c).min()
    assert SPEC.value(net, x) == pytest.approx(minimum)
    assert minimum <= sampled + 1e-9
    assert sampled - minimum < 0.02


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("offset", [0.02, -0.02])
def test_relu_branch_and_bound_is_complete(seed, offset):
    net, lo, hi = problem(seed)
    spec = shifted(net, lo, hi, offset)
    result = verify(net, spec, lo, hi, attack=False, max_nodes=5000)
    assert result.status == ("verified" if offset > 0 else "falsified")
    if offset > 0:
        assert 0 <= result.lower_bound <= offset + 1e-6
    else:
        assert spec.value(net, result.counterexample) < 0
        assert np.all(result.counterexample >= lo) and np.all(result.counterexample <= hi)


@pytest.mark.parametrize("heuristic", ["babsr", "width", "random"])
def test_every_branching_heuristic_reaches_the_same_answer(heuristic):
    net, lo, hi = problem(1)
    spec = shifted(net, lo, hi, 0.01)
    assert verify(net, spec, lo, hi, heuristic=heuristic, max_nodes=5000).status == "verified"


@pytest.mark.parametrize("offset", [0.05, -0.05])
def test_input_splitting_agrees_with_ground_truth(offset):
    net, lo, hi = problem(2)
    result = verify_input_split(net, shifted(net, lo, hi, offset), lo, hi)
    assert result.status == ("verified" if offset > 0 else "falsified")


def test_exhausted_budget_reports_a_valid_bound():
    net = Network.random((5, 20, 20, 2), 4)
    lo, hi = -np.ones(5), np.ones(5)
    attack_value = pgd_attack(net, SPEC, lo, hi, restarts=20)[0]
    spec = Spec(SPEC.c, -attack_value + 1e-3)
    result = verify(net, spec, lo, hi, max_nodes=3, attack=False)
    assert result.status in ("unknown", "falsified")
    if result.status == "unknown":
        assert result.lower_bound < 0 and result.nodes <= 3


def test_robustness_query_finds_adversarial_input():
    net = Network([np.array([[1.0, 0.0], [0.0, 1.0]])], [np.zeros(2)])
    x = np.array([1.0, 0.0])
    assert verify_robustness(net, x, 0, 0.4).status == "verified"
    broken = verify_robustness(net, x, 0, 0.6)
    assert broken.status == "falsified"
    assert net.forward(broken.counterexample).argmax() == 1


def test_robustness_specs_and_network_validation():
    specs = robustness_specs(1, 3)
    assert [s.c.tolist() for s in specs] == [[-1, 1, 0], [0, 1, -1]]
    with pytest.raises(ValueError):
        Network([np.ones((3, 2)), np.ones((2, 4))], [np.zeros(3), np.zeros(2)])


def test_leaf_linear_programs_complete_the_search_without_optimisation():
    """With the multipliers frozen at zero only the leaf LP can use the splits."""
    calls = 0
    for seed in range(6):
        net, lo, hi = problem(seed)
        spec = shifted(net, lo, hi, 0.002)
        result = verify(net, spec, lo, hi, iterations=0, attack=False, max_nodes=20000)
        assert result.status == "verified"
        calls += result.lp_calls
    assert calls > 0

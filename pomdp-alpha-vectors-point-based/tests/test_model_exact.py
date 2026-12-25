import numpy as np
import pytest

from pomdp_planning import (POMDP, AlphaSet, incremental_pruning, max_advantage, prune,
                            random_pomdp, rock_sample, tiger)


def expectimax(model, b, depth):
    """Brute-force finite-horizon value over the belief tree."""
    if depth == 0:
        return 0.0
    best = -np.inf
    for a in range(model.n_actions):
        probs, posts = model.successors(b, a)
        future = sum(p * expectimax(model, q, depth - 1) for p, q in zip(probs, posts) if p > 0)
        best = max(best, float(b @ model.R[:, a]) + model.gamma * future)
    return best


def test_tiger_bayes_update():
    m = tiger()
    once = m.update(m.b0, 0, 0)
    assert once == pytest.approx([0.85, 0.15])
    twice = m.update(once, 0, 0)
    assert twice[0] == pytest.approx(0.85**2 / (0.85**2 + 0.15**2))


def test_successors_average_to_predicted_belief():
    m = random_pomdp(4, 3, 3, seed=1)
    b = np.array([0.1, 0.2, 0.3, 0.4])
    for a in range(m.n_actions):
        probs, posts = m.successors(b, a)
        assert probs.sum() == pytest.approx(1.0)
        assert probs @ posts == pytest.approx(b @ m.T[a])


def test_invalid_model_rejected():
    m = tiger()
    with pytest.raises(ValueError):
        POMDP(m.T * 0.5, m.Z, m.R, 0.9, m.b0)
    with pytest.raises(ValueError):
        POMDP(m.T, m.Z, m.R, 1.0, m.b0)


def test_rock_sample_structure():
    m = rock_sample()
    assert (m.n_states, m.n_actions, m.n_obs) == (129, 8, 2)
    assert m.terminal.sum() == 1
    assert np.all(m.R[m.terminal] == 0)


def test_max_advantage_matches_grid_search():
    rng = np.random.default_rng(3)
    grid = np.linspace(0, 1, 20001)
    beliefs = np.stack([grid, 1 - grid], axis=1)
    for _ in range(20):
        w, others = rng.normal(size=2), rng.normal(size=(5, 2))
        value, b = max_advantage(w, others)
        brute = np.min(beliefs @ (w - others).T, axis=1).max()
        assert value == pytest.approx(brute, abs=1e-3)
        assert np.min((w - others) @ b) == pytest.approx(value, abs=1e-8)


def test_prune_preserves_surface_and_is_minimal():
    rng = np.random.default_rng(5)
    full = AlphaSet(rng.normal(size=(60, 4)), np.arange(60))
    small = prune(full)
    beliefs = rng.dirichlet(np.ones(4), size=2000)
    assert (beliefs @ small.vectors.T).max(1) == pytest.approx((beliefs @ full.vectors.T).max(1))
    assert len(small) < len(full)
    for i in range(len(small)):
        rest = np.delete(small.vectors, i, axis=0)
        assert max_advantage(small.vectors[i], rest)[0] > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_backups_equal_belief_tree_search(seed):
    m = random_pomdp(3, 2, 2, seed=seed)
    result = incremental_pruning(m, horizon=4, epsilon=0.0)
    rng = np.random.default_rng(seed)
    for b in rng.dirichlet(np.ones(3), size=8):
        assert result.alphas.value(b) == pytest.approx(expectimax(m, b, 4), abs=1e-7)


def test_tiger_discounted_optimum():
    result = incremental_pruning(tiger(gamma=0.75), epsilon=1e-4)
    assert result.error_bound <= 1e-4
    assert result.alphas.value(np.array([0.5, 0.5])) == pytest.approx(1.933, abs=2e-3)
    assert result.alphas.action(np.array([0.5, 0.5])) == 0
    assert result.alphas.action(np.array([0.999, 0.001])) == 2

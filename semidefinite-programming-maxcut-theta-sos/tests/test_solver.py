import numpy as np
import pytest

from conic_relax import Block, SDPProblem, solve_sdp


def test_smallest_eigenvalue_as_sdp():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((8, 8))
    c = m + m.T
    res = solve_sdp(SDPProblem([Block(c, np.eye(8)[None])], [1.0]))
    assert res.status == "optimal"
    assert res.primal_objective == pytest.approx(np.linalg.eigvalsh(c)[0], abs=1e-6)


def test_linear_program_block():
    # max 3u + 2v with u + v <= 4 and u + 3v <= 6 has optimum 12 at (4, 0).
    a = np.array([[1.0, 1, 1, 0], [1, 3, 0, 1]])
    res = solve_sdp(SDPProblem([Block(np.array([-3.0, -2, 0, 0]), a)], [4.0, 6.0]))
    assert res.primal_objective == pytest.approx(-12.0, abs=1e-6)
    np.testing.assert_allclose(res.x[0][:2], [4, 0], atol=1e-5)


def test_random_problem_satisfies_optimality_conditions():
    rng = np.random.default_rng(2)
    n, m = 7, 6
    a = rng.standard_normal((m, n, n))
    a = a + a.transpose(0, 2, 1)
    root = rng.standard_normal((n, n))
    b = np.einsum("kij,ij->k", a, root @ root.T)
    res = solve_sdp(SDPProblem([Block(np.eye(n), a)], b))
    assert res.status == "optimal"
    assert res.gap < 1e-6
    np.testing.assert_allclose(np.einsum("kij,ij->k", a, res.x[0]), b, atol=1e-5)
    assert np.linalg.eigvalsh(res.x[0])[0] > -1e-9
    assert np.linalg.eigvalsh(res.z[0])[0] > -1e-9
    assert 0 <= np.vdot(res.x[0], res.z[0]) < 1e-5


def test_infeasible_problem_is_reported():
    # A PSD matrix cannot have negative trace.
    res = solve_sdp(SDPProblem([Block(np.eye(3), np.eye(3)[None])], [-1.0]))
    assert res.status == "failed"


def test_shape_validation():
    with pytest.raises(ValueError):
        Block(np.eye(3), np.zeros((2, 4, 4)))
    with pytest.raises(ValueError):
        SDPProblem([Block(np.eye(3), np.eye(3)[None])], [1.0, 2.0])

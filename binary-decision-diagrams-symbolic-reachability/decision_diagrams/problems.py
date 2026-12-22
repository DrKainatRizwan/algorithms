"""Classic combinatorial and hardware problems encoded as BDDs."""

from __future__ import annotations

from typing import Hashable, Sequence

from .manager import BDD, FALSE, TRUE


def queens(n: int) -> tuple[BDD, int]:
    """Constraint BDD of the ``n``-queens problem; variable ``r * n + c``."""
    bdd = BDD(n * n)
    board = [[bdd.var(r * n + c) for c in range(n)] for r in range(n)]
    result = TRUE
    for r in range(n):
        row = FALSE
        for c in range(n):
            attacked = [
                board[i][j]
                for i in range(n)
                for j in range(n)
                if (i, j) != (r, c)
                and (i == r or j == c or abs(i - r) == abs(j - c))
            ]
            safe = bdd.and_(*[bdd.not_(q) for q in attacked])
            result = bdd.and_(result, bdd.implies(board[r][c], safe))
            row = bdd.or_(row, board[r][c])
        result = bdd.and_(result, row)
    return bdd, result


def adder_outputs(
    bdd: BDD,
    a: Sequence[int],
    b: Sequence[int],
    architecture: str = "ripple",
    faulty_bit: int | None = None,
) -> list[int]:
    """Sum bits (LSB first, then carry out) of an adder over variable indices.

    ``architecture`` is ``"ripple"`` or ``"lookahead"``.  ``faulty_bit``
    replaces the carry generator ``a & b`` at that position by ``a | b``.
    """
    if architecture not in ("ripple", "lookahead"):
        raise ValueError("unknown architecture")
    generate, propagate = [], []
    for i, (x, y) in enumerate(zip(a, b)):
        fx, fy = bdd.var(x), bdd.var(y)
        generate.append(bdd.or_(fx, fy) if i == faulty_bit else bdd.and_(fx, fy))
        propagate.append(bdd.xor(fx, fy))
    carry = FALSE
    outputs = []
    for i in range(len(generate)):
        outputs.append(bdd.xor(propagate[i], carry))
        if architecture == "ripple":
            carry = bdd.or_(generate[i], bdd.and_(propagate[i], carry))
        else:
            terms = [
                bdd.and_(generate[j], *propagate[j + 1 : i + 1]) for j in range(i + 1)
            ]
            carry = bdd.or_(*terms)
    outputs.append(carry)
    return outputs


def achilles_function(bdd: BDD, pairs: int) -> int:
    """``x0 x_k + x1 x_{k+1} + ...``: exponential in this order, linear once paired."""
    if bdd.num_vars < 2 * pairs:
        raise ValueError("manager has too few variables")
    return bdd.or_(
        *[bdd.and_(bdd.var(i), bdd.var(i + pairs)) for i in range(pairs)]
    )


def network_reliability(
    edges: Sequence[tuple[Hashable, Hashable]],
    probabilities: Sequence[float],
    source: Hashable,
    target: Hashable,
) -> float:
    """Exact two-terminal reliability of an undirected network.

    Each edge gets a variable.  "Vertex is connected to the source" is computed
    as the least fixed point of one Bellman-Ford-style relaxation, after which
    the probability is a single linear pass over the target's diagram.
    """
    if len(edges) != len(probabilities):
        raise ValueError("one probability per edge is required")
    bdd = BDD(len(edges))
    reach: dict[Hashable, int] = {v: FALSE for edge in edges for v in edge}
    reach[source] = TRUE
    reach.setdefault(target, FALSE)
    changed = True
    while changed:
        changed = False
        for i, (u, v) in enumerate(edges):
            alive = bdd.var(i)
            for x, y in ((u, v), (v, u)):
                updated = bdd.or_(reach[y], bdd.and_(reach[x], alive))
                if updated != reach[y]:
                    reach[y] = updated
                    changed = True
    return bdd.probability(reach[target], dict(enumerate(probabilities)))

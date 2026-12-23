"""Sum-check applications: matrix products, triangle counting and #SAT."""

from __future__ import annotations

from typing import Sequence

from .field import Field, log2_exact
from .sumcheck import SumcheckProof, sumcheck_prove, sumcheck_verify
from .transcript import Transcript, VerificationError

Matrix = Sequence[Sequence[int]]
#: A clause is a tuple of non-zero literals in DIMACS style, e.g. ``(1, -3)``.
Clause = tuple[int, ...]


def _flatten(field: Field, m: Matrix) -> list[int]:
    n = len(m)
    log2_exact(n)
    if any(len(row) != n for row in m):
        raise ValueError("matrices must be square")
    return [v % field.p for row in m for v in row]


def matmul(field: Field, a: Matrix, b: Matrix) -> list[list[int]]:
    """Schoolbook matrix product over the field."""
    columns = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) % field.p for col in columns]
            for row in a]


def _matmul_start(field: Field, a: Matrix, b: Matrix, c: Matrix):
    flat = [_flatten(field, m) for m in (a, b, c)]
    transcript = Transcript("matmul")
    transcript.absorb_ints("field", [field.p])
    for name, values in zip("abc", flat):
        transcript.absorb_ints(name, values)
    k = log2_exact(len(a))
    r = [transcript.challenge(field.p) for _ in range(2 * k)]
    return flat, k, r, transcript


def prove_matmul(field: Field, a: Matrix, b: Matrix, c: Matrix) -> SumcheckProof:
    """Thaler's protocol for ``C = AB``: O(n^2) prover work beyond computing C."""
    (fa, fb, _), k, r, transcript = _matmul_start(field, a, b, c)
    n = 1 << k
    row_eq, col_eq = field.eq_table(r[:k]), field.eq_table(r[k:])
    left = [sum(row_eq[i] * fa[i * n + j] for i in range(n)) % field.p
            for j in range(n)]
    right = [sum(col_eq[l] * fb[j * n + l] for l in range(n)) % field.p
             for j in range(n)]
    proof, _, _ = sumcheck_prove(field, [left, right], [(1, (0, 1))], transcript)
    return proof


def verify_matmul(field: Field, a: Matrix, b: Matrix, c: Matrix,
                  proof: SumcheckProof) -> None:
    """Verify ``C = AB`` with O(n^2) field operations."""
    (fa, fb, fc), k, r, transcript = _matmul_start(field, a, b, c)
    claim = field.mle_eval(fc, r)
    s, final = sumcheck_verify(field, claim, proof, k, 2, transcript)
    if field.mle_eval(fa, r[:k] + s) * field.mle_eval(fb, s + r[k:]) % field.p != final:
        raise VerificationError("final evaluation check failed")


def _triangle_start(field: Field, adjacency: Matrix, count: int):
    flat = _flatten(field, adjacency)
    n = len(adjacency)
    if field.p <= n**3:
        raise ValueError("field too small: the count could wrap around")
    for i in range(n):
        if adjacency[i][i] or any(adjacency[i][j] != adjacency[j][i] or
                                  adjacency[i][j] not in (0, 1) for j in range(n)):
            raise ValueError("expected a simple undirected graph")
    transcript = Transcript("triangles")
    transcript.absorb_ints("statement", [field.p, count] + flat)
    return flat, n, transcript


def prove_triangles(field: Field, adjacency: Matrix) -> tuple[int, SumcheckProof]:
    """Count triangles and prove the count via ``sum A(x,y) A(y,z) A(x,z)``."""
    n = len(adjacency)
    xy = [adjacency[x][y] for x in range(n) for y in range(n) for _ in range(n)]
    yz = [adjacency[y][z] for _ in range(n) for y in range(n) for z in range(n)]
    xz = [adjacency[x][z] for x in range(n) for _ in range(n) for z in range(n)]
    count = sum(a * b * c for a, b, c in zip(xy, yz, xz)) // 6
    _, _, transcript = _triangle_start(field, adjacency, count)
    proof, _, _ = sumcheck_prove(field, [xy, yz, xz], [(1, (0, 1, 2))], transcript)
    return count, proof


def verify_triangles(field: Field, adjacency: Matrix, count: int,
                     proof: SumcheckProof) -> None:
    """Verify a triangle count with three O(n^2) extension evaluations."""
    flat, n, transcript = _triangle_start(field, adjacency, count)
    if not 0 <= count <= n * (n - 1) * (n - 2) // 6:
        raise VerificationError("count out of range")
    k = log2_exact(n)
    s, final = sumcheck_verify(field, 6 * count, proof, 3 * k, 3, transcript)
    x, y, z = s[:k], s[k:2 * k], s[2 * k:]
    value = 1
    for point in (x + y, y + z, x + z):
        value = value * field.mle_eval(flat, point) % field.p
    if value != final:
        raise VerificationError("final evaluation check failed")


def _check_cnf(field: Field, clauses: Sequence[Clause], n: int) -> None:
    if not clauses or n < 1:
        raise ValueError("need at least one clause and one variable")
    if field.p <= max(1 << n, len(clauses)):
        raise ValueError("field too small for this formula")
    for clause in clauses:
        names = [abs(lit) for lit in clause]
        if not names or len(set(names)) != len(names) or not all(
                1 <= v <= n for v in names):
            raise ValueError(f"invalid clause {clause}")


def clause_value(field: Field, clause: Clause, point: Sequence[int]) -> int:
    """Arithmetisation ``1 - prod(1 - literal)`` of a disjunction."""
    falsified = 1
    for lit in clause:
        x = point[abs(lit) - 1]
        falsified = falsified * ((1 - x) if lit > 0 else x) % field.p
    return (1 - falsified) % field.p


def _cnf_transcript(field: Field, clauses: Sequence[Clause], n: int,
                    count: int) -> Transcript:
    transcript = Transcript("sharp-sat")
    transcript.absorb_ints("header", [field.p, n, count, len(clauses)])
    for clause in clauses:
        transcript.absorb_ints("clause", [2 * abs(l) + (l < 0) for l in clause])
    return transcript


def prove_model_count(field: Field, clauses: Sequence[Clause],
                      n: int) -> tuple[int, SumcheckProof]:
    """Prove the number of satisfying assignments (Lund et al.).

    The prover is exponential in ``n``, as it must be for a #P-complete count.
    """
    _check_cnf(field, clauses, n)
    tables = []
    for clause in clauses:
        tables.append([
            clause_value(field, clause, [(x >> (n - 1 - i)) & 1 for i in range(n)])
            for x in range(1 << n)
        ])
    count = sum(all(t[x] for t in tables) for x in range(1 << n))
    terms = [(1, tuple(range(len(clauses))))]
    proof, _, _ = sumcheck_prove(
        field, tables, terms, _cnf_transcript(field, clauses, n, count))
    return count, proof


def verify_model_count(field: Field, clauses: Sequence[Clause], n: int,
                       count: int, proof: SumcheckProof) -> None:
    """Verify a model count in time polynomial in the formula size."""
    _check_cnf(field, clauses, n)
    if not 0 <= count <= 1 << n:
        raise VerificationError("count out of range")
    point, final = sumcheck_verify(
        field, count, proof, n, len(clauses),
        _cnf_transcript(field, clauses, n, count))
    value = 1
    for clause in clauses:
        value = value * clause_value(field, clause, point) % field.p
    if value != final:
        raise VerificationError("final evaluation check failed")

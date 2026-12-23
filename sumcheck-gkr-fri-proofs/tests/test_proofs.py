import copy
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from succinct_proofs import (  # noqa: E402
    GOLDILOCKS as F, Circuit, Field, FriParams, Gate, MerkleTree,
    PolynomialCommitment, Transcript, VerificationError, fri_prove,
    fri_verify, gkr_prove, gkr_verify, sumcheck_prove, sumcheck_verify,
)
from succinct_proofs.applications import (  # noqa: E402
    matmul, prove_matmul, prove_model_count, prove_triangles, verify_matmul,
    verify_model_count, verify_triangles,
)
from succinct_proofs.gkr import matmul_circuit, sum_of_powers_circuit  # noqa: E402
from succinct_proofs.sumcheck import cheating_prove, hypercube_sum  # noqa: E402


def rand(rng, n):
    return [rng.randrange(F.p) for _ in range(n)]


def square(rng, n):
    return [rand(rng, n) for _ in range(n)]


def test_ntt_matches_horner_and_inverts():
    rng = random.Random(1)
    coeffs = rand(rng, 16)
    values = F.ntt(coeffs, 32, offset=7)
    w = F.root_of_unity(32)
    assert values == [F.poly_eval(coeffs, 7 * pow(w, i, F.p) % F.p) for i in range(32)]
    assert F.intt(values, offset=7) == coeffs + [0] * 16


def test_multilinear_extension_agrees_on_cube_and_with_eq_table():
    rng = random.Random(2)
    table = rand(rng, 16)
    for i in range(16):
        assert F.mle_eval(table, [(i >> (3 - k)) & 1 for k in range(4)]) == table[i]
    point = rand(rng, 4)
    direct = sum(e * t for e, t in zip(F.eq_table(point), table)) % F.p
    assert F.mle_eval(table, point) == direct


def test_interpolation_and_batch_inverse():
    rng = random.Random(3)
    coeffs, x = rand(rng, 5), rng.randrange(F.p)
    evals = [F.poly_eval(coeffs, i) for i in range(5)]
    assert F.interpolate_at(evals, x) == F.poly_eval(coeffs, x)
    values = [v or 1 for v in rand(rng, 9)]
    assert all(a * b % F.p == 1 for a, b in zip(values, F.batch_inverse(values)))


def test_merkle_paths_reject_wrong_leaf_and_index():
    leaves = [(i, i * i) for i in range(16)]
    tree = MerkleTree(leaves)
    assert all(MerkleTree.verify(tree.root, 16, i, leaves[i], tree.path(i))
               for i in range(16))
    assert not MerkleTree.verify(tree.root, 16, 3, leaves[4], tree.path(3))
    assert not MerkleTree.verify(tree.root, 16, 4, leaves[3], tree.path(3))


def test_sumcheck_completeness_and_final_value():
    rng = random.Random(4)
    tables = [rand(rng, 32) for _ in range(3)]
    terms = [(1, (0, 1, 2)), (5, (1,))]
    claim = hypercube_sum(F, tables, terms)
    proof, point, finals = sumcheck_prove(F, tables, terms, Transcript("t"))
    got_point, final = sumcheck_verify(F, claim, proof, 5, 3, Transcript("t"))
    assert got_point == point
    assert final == (finals[0] * finals[1] * finals[2] + 5 * finals[1]) % F.p
    with pytest.raises(VerificationError):
        sumcheck_verify(F, claim + 1, proof, 5, 3, Transcript("t"))


def test_cheating_prover_success_rate_matches_theory():
    small = Field(97)
    rng = random.Random(5)
    tables = [[rng.randrange(97) for _ in range(16)] for _ in range(2)]
    terms = [(1, (0, 1))]
    claim = (hypercube_sum(small, tables, terms) + 1) % 97
    wins, trials = 0, 1500
    for t in range(trials):
        proof = cheating_prove(small, tables, terms, claim,
                               Transcript(f"c{t}"), rng)
        point, final = sumcheck_verify(
            small, claim, proof, 4, 2, Transcript(f"c{t}"))
        truth = small.mle_eval(tables[0], point) * small.mle_eval(tables[1], point)
        wins += truth % 97 == final
    expected = 1 - (1 - 2 / 97) ** 4
    assert abs(wins / trials - expected) < 0.025


def test_matmul_proof_accepts_truth_and_rejects_one_wrong_entry():
    rng = random.Random(6)
    a, b = square(rng, 8), square(rng, 8)
    c = matmul(F, a, b)
    verify_matmul(F, a, b, c, prove_matmul(F, a, b, c))
    c[3][5] = (c[3][5] + 1) % F.p
    with pytest.raises(VerificationError):
        verify_matmul(F, a, b, c, prove_matmul(F, a, b, c))


def test_triangle_count_matches_brute_force():
    rng = random.Random(7)
    n = 8
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            adj[i][j] = adj[j][i] = int(rng.random() < 0.6)
    brute = sum(adj[i][j] and adj[j][k] and adj[i][k]
                for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n))
    count, proof = prove_triangles(F, adj)
    assert count == brute
    verify_triangles(F, adj, count, proof)
    with pytest.raises(VerificationError):
        verify_triangles(F, adj, count + 1, proof)


def test_model_count_proof():
    clauses = [(1, -2), (2, 3), (-1, -4), (4, -3, 5)]
    n = 5
    brute = sum(
        all(any(((x >> (abs(l) - 1)) & 1) == (l > 0) for l in c) for c in clauses)
        for x in range(1 << n))
    count, proof = prove_model_count(F, clauses, n)
    assert count == brute
    verify_model_count(F, clauses, n, count, proof)
    with pytest.raises(VerificationError):
        verify_model_count(F, clauses, n, count - 1, proof)


def test_gkr_matrix_circuit_completeness():
    rng = random.Random(8)
    a, b = square(rng, 4), square(rng, 4)
    inputs = [v for m in (a, b) for row in m for v in row]
    circuit = matmul_circuit(4)
    outputs, proof = gkr_prove(F, circuit, inputs)
    assert outputs == [v for row in matmul(F, a, b) for v in row]
    gkr_verify(F, circuit, inputs, outputs, proof)


def test_gkr_random_circuits_with_mixed_gates():
    rng = random.Random(9)
    for _ in range(10):
        width, layers = 8, []
        for size in (16, 4, 8, 2):
            layers.append(tuple(
                Gate(rng.choice(["add", "mul"]), rng.randrange(width),
                     rng.randrange(width)) for _ in range(size)))
            width = size
        circuit = Circuit(8, tuple(layers))
        inputs = rand(rng, 8)
        outputs, proof = gkr_prove(F, circuit, inputs)
        assert outputs == circuit.evaluate(F, inputs)[-1]
        gkr_verify(F, circuit, inputs, outputs, proof)


def test_gkr_rejects_tampering():
    circuit = sum_of_powers_circuit(8, 3)
    inputs = list(range(2, 10))
    outputs, proof = gkr_prove(F, circuit, inputs)
    assert outputs == [sum(x**8 for x in inputs) % F.p]
    gkr_verify(F, circuit, inputs, outputs, proof)
    bad_claim = copy.deepcopy(proof)
    bad_claim.layers[-1].value_left = (bad_claim.layers[-1].value_left + 1) % F.p
    bad_round = copy.deepcopy(proof)
    bad_round.layers[0].right_phase.rounds[0][2] ^= 1
    for args in [(inputs, [(outputs[0] + 1) % F.p], proof),
                 (inputs[::-1], outputs, proof),
                 (inputs, outputs, bad_claim),
                 (inputs, outputs, bad_round)]:
        with pytest.raises(VerificationError):
            gkr_verify(F, circuit, *args)


def test_circuit_validation():
    with pytest.raises(ValueError):
        Circuit(4, ((Gate("add", 0, 4),),))
    with pytest.raises(ValueError):
        Circuit(3, ((Gate("add", 0, 1),),))


@pytest.mark.parametrize("degree_bound,final_bound", [(64, 4), (32, 1), (4, 4)])
def test_fri_accepts_low_degree_words(degree_bound, final_bound):
    params = FriParams(F, degree_bound, final_bound=final_bound, queries=12)
    word = F.ntt(rand(random.Random(10), degree_bound), params.domain_size, 7)
    proof, _ = fri_prove(params, word, Transcript("f"))
    assert len(fri_verify(params, proof, Transcript("f"))) == 12


def test_fri_rejects_high_degree_and_tampered_proofs():
    params = FriParams(F, 32, queries=20)
    rng = random.Random(11)
    noise = rand(rng, params.domain_size)
    proof, _ = fri_prove(params, noise, Transcript("f"))
    with pytest.raises(VerificationError):
        fri_verify(params, proof, Transcript("f"))
    word = F.ntt(rand(rng, 32), params.domain_size, 7)
    proof, _ = fri_prove(params, word, Transcript("f"))
    proof.queries[0][1].pair = (proof.queries[0][1].pair[0] ^ 1,
                                proof.queries[0][1].pair[1])
    with pytest.raises(VerificationError):
        fri_verify(params, proof, Transcript("f"))


def test_fri_detects_sparse_corruption_exactly_when_queried():
    params = FriParams(F, 32, blowup=4, queries=8)
    rng = random.Random(12)
    clean = F.ntt(rand(rng, 32), params.domain_size, 7)
    bad = list(clean)
    corrupted = set(rng.sample(range(params.domain_size // 2), 6))
    for i in corrupted:
        bad[i] = (bad[i] + 1) % F.p
    outcomes = set()
    for t in range(40):
        proof, indices = fri_prove(params, bad, Transcript(f"s{t}"), clean)
        try:
            fri_verify(params, proof, Transcript(f"s{t}"))
            accepted = True
        except VerificationError:
            accepted = False
        assert accepted == corrupted.isdisjoint(indices)
        outcomes.add(accepted)
    assert outcomes == {True, False}


def test_polynomial_commitment_opening():
    scheme = PolynomialCommitment(FriParams(F, 64, queries=16))
    rng = random.Random(13)
    coeffs = rand(rng, 64)
    root, state = scheme.commit(coeffs)
    z = 123456789
    y, proof = scheme.open(state, z)
    assert y == F.poly_eval(coeffs, z)
    scheme.verify(root, z, y, proof)
    other_root, _ = scheme.commit(rand(rng, 64))
    for args in [(root, z, (y + 1) % F.p), (root, z + 1, y), (other_root, z, y)]:
        with pytest.raises(VerificationError):
            scheme.verify(*args, proof)
    with pytest.raises(ValueError):
        scheme.open(state, scheme.params.offset)

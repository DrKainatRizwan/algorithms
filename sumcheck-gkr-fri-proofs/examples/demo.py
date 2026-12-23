"""Tour of the three proof systems with timings and soundness experiments."""

import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from succinct_proofs import (  # noqa: E402
    GOLDILOCKS as F, Field, FriParams, PolynomialCommitment, Transcript,
    VerificationError, fri_prove, fri_verify, gkr_prove, gkr_verify,
    sumcheck_verify,
)
from succinct_proofs.applications import (  # noqa: E402
    matmul, prove_matmul, prove_model_count, prove_triangles, verify_matmul,
    verify_model_count, verify_triangles,
)
from succinct_proofs.gkr import matmul_circuit  # noqa: E402
from succinct_proofs.sumcheck import cheating_prove, hypercube_sum  # noqa: E402


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, (time.perf_counter() - start) * 1000


def accepts(fn, *args) -> bool:
    try:
        fn(*args)
        return True
    except VerificationError:
        return False


def main() -> None:
    rng = random.Random(2024)

    print("== Matrix multiplication (sum-check) ==")
    print("    n  multiply ms  prove ms  verify ms  proof elems")
    for n in (16, 32, 64):
        a = [[rng.randrange(F.p) for _ in range(n)] for _ in range(n)]
        b = [[rng.randrange(F.p) for _ in range(n)] for _ in range(n)]
        c, t_mul = timed(matmul, F, a, b)
        proof, t_p = timed(prove_matmul, F, a, b, c)
        _, t_v = timed(verify_matmul, F, a, b, c, proof)
        print(f"{n:5d}  {t_mul:11.1f}  {t_p:8.1f}  {t_v:9.1f}  "
              f"{proof.size_in_elements():11d}")

    print("\n== Triangle counting and #SAT ==")
    n = 16
    adj = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            adj[i][j] = adj[j][i] = int(rng.random() < 0.4)
    count, proof = prove_triangles(F, adj)
    print(f"G(16, 0.4): {count} triangles, accepted="
          f"{accepts(verify_triangles, F, adj, count, proof)}, off-by-one accepted="
          f"{accepts(verify_triangles, F, adj, count + 1, proof)}")
    clauses = [tuple(v if rng.random() < 0.5 else -v
                     for v in rng.sample(range(1, 11), 3)) for _ in range(12)]
    count, proof = prove_model_count(F, clauses, 10)
    print(f"3-CNF (10 vars, 12 clauses): {count} models, accepted="
          f"{accepts(verify_model_count, F, clauses, 10, count, proof)}")

    print("\n== GKR on matrix-product circuits ==")
    print("    n   gates  eval ms  prove ms  verify ms  proof elems")
    for n in (4, 8, 16):
        circuit = matmul_circuit(n)
        inputs = [rng.randrange(F.p) for _ in range(2 * n * n)]
        _, t_e = timed(circuit.evaluate, F, inputs)
        (outputs, proof), t_p = timed(gkr_prove, F, circuit, inputs)
        _, t_v = timed(gkr_verify, F, circuit, inputs, outputs, proof)
        print(f"{n:5d}  {circuit.size:6d}  {t_e:7.1f}  {t_p:8.1f}  {t_v:9.1f}  "
              f"{proof.size_in_elements():11d}")

    print("\n== Sum-check soundness in F_97 (6 variables, degree 3) ==")
    small = Field(97)
    tables = [[rng.randrange(97) for _ in range(64)] for _ in range(3)]
    terms = [(1, (0, 1, 2))]
    claim = (hypercube_sum(small, tables, terms) + 1) % 97
    wins, trials = 0, 2000
    for t in range(trials):
        proof = cheating_prove(small, tables, terms, claim, Transcript(f"a{t}"), rng)
        point, final = sumcheck_verify(small, claim, proof, 6, 3, Transcript(f"a{t}"))
        truth = 1
        for table in tables:
            truth = truth * small.mle_eval(table, point) % 97
        wins += truth == final
    print(f"false claim accepted: measured {wins / trials:.4f}, "
          f"predicted {1 - (1 - 3 / 97) ** 6:.4f}")

    print("\n== FRI: acceptance of a corrupted codeword ==")
    params = FriParams(F, 64, blowup=4, queries=10)
    clean = F.ntt([rng.randrange(F.p) for _ in range(64)], params.domain_size, 7)
    half = params.domain_size // 2
    print("corrupted leaves  measured  predicted   (200 trials)")
    for fraction in (0.05, 0.10, 0.25):
        bad = list(clean)
        k = round(fraction * half)
        for i in rng.sample(range(half), k):
            bad[i] = (bad[i] + 1) % F.p
        ok = 0
        for t in range(200):
            proof, _ = fri_prove(params, bad, Transcript(f"{k}-{t}"), clean)
            ok += accepts(fri_verify, params, proof, Transcript(f"{k}-{t}"))
        print(f"{k / half:16.3f}  {ok / 200:8.3f}  {(1 - k / half) ** 10:9.3f}")

    print("\n== FRI polynomial commitment (blowup 8, 30 queries) ==")
    print("degree  commit ms  open ms  verify ms  proof KiB  coeffs KiB")
    for n in (256, 1024, 4096):
        scheme = PolynomialCommitment(FriParams(F, n))
        coeffs = [rng.randrange(F.p) for _ in range(n)]
        (root, state), t_c = timed(scheme.commit, coeffs)
        (y, proof), t_o = timed(scheme.open, state, 987654321)
        _, t_v = timed(scheme.verify, root, 987654321, y, proof)
        print(f"{n:6d}  {t_c:9.1f}  {t_o:7.1f}  {t_v:9.1f}  "
              f"{proof.size_in_bytes() / 1024:9.1f}  {8 * n / 1024:10.1f}")


if __name__ == "__main__":
    main()

"""Demo: commitments, VSS, DKG and accumulators."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vss_commitments import *  # noqa: E402,F403


def main() -> None:
    t0 = time.perf_counter()
    G = SchnorrGroup.generate(128, seed=5)
    print(f"Group: {G.p.bit_length()}-bit safe prime, valid={G.validate()}")
    rng = random.Random(0)
    P = Pedersen(G)
    c1, r1 = P.commit(100, rng=rng)
    c2, r2 = P.commit(23, rng=rng)
    print("Homomorphic sum opens to 123:", P.verify(P.add(c1, c2), 123, r1 + r2))

    for name, cls in (("Feldman", Feldman), ("Pedersen", PedersenVSS)):
        v = cls(G, 4, 9)
        d = v.deal(424242, rng)
        ok = sum(v.verify_share(s, d.commitments) for s in d.shares)
        print(f"{name} VSS (t=4,n=9): {ok}/9 shares verify, recovered={v.reconstruct(d.shares[4:])}")
        s = list(d.shares[0])
        s[1] = (s[1] + 1) % G.q
        print(f"  tampered share accepted: {v.verify_share(tuple(s), d.commitments)}")

    res = run_dkg(G, 3, 6, rng, cheaters={3: 5})
    x = recover_secret(G, res, [1, 2, 6])
    print(f"DKG: disqualified={res.disqualified}, key consistent={pow(G.g, x, G.p) == res.public_key}")

    acc = RSAAccumulator(512, seed=1)
    items = [f"user{i}".encode() for i in range(50)]
    for it in items:
        acc.add(it)
    w = acc.membership_witness(items[7])
    print("Membership of user7:", acc.verify_membership(items[7], w))
    nw = acc.non_membership_witness(b"mallory")
    print("Non-membership of mallory:", acc.verify_non_membership(b"mallory", nw))
    acc.remove(items[20])
    w2 = acc.update_witness_on_delete(w, items[7], items[20], acc.value)
    print("Witness survives deletion of user20:", acc.verify_membership(items[7], w2))
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

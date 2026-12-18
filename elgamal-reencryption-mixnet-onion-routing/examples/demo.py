"""Demo: verifiable re-encryption mixnet, onion routing and timing attacks."""
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mixnet_toolkit import (Group, MixNode, batch_mix_cascade_entropy, build_onion,  # noqa: E402
                            combine_public_keys, combine_shares, decrypt, encrypt, keygen,
                            mixnet_pipeline, partial_decrypt, peel, simulate_sg_mix,
                            timing_attack, verify_share, verify_shuffle, verify_transcript, shuffle)

G = Group.default()
rng = random.Random(2024)

print("== Re-encryption mixnet (3 servers, 10 ballots) ==")
kps = [keygen(G, rng) for _ in range(3)]
h = combine_public_keys(G, [k.h for k in kps])
ballots = [encrypt(G, h, 100 + i, rng) for i in range(10)]
t = time.time()
out, tr = mixnet_pipeline(G, h, ballots, 3, rng, rounds=16)
print(f"proved 3 shuffles in {time.time()-t:.2f}s; transcript valid: {verify_transcript(G, h, tr)}")
plain = []
for c in out:
    shares = [partial_decrypt(k, c, rng) for k in kps]
    assert all(verify_share(G, k.h, c, s) for k, s in zip(kps, shares))
    plain.append(G.decode(combine_shares(G, c, shares)))
print("input order :", [100 + i for i in range(10)])
print("output order:", plain)

print("\n== Cheating server detection ==")
o, p = shuffle(G, h, ballots, rng, rounds=16)
forged = list(o)
forged[0] = encrypt(G, h, 999, rng)
print("honest verifies:", verify_shuffle(G, h, ballots, o, p), "| forged verifies:",
      verify_shuffle(G, h, ballots, forged, p))

print("\n== Onion routing through 3 batch mixes ==")
mk = [keygen(G, rng) for _ in range(3)]
nodes = [MixNode(G, k.x, random.Random(i), threshold=6) for i, k in enumerate(mk)]
msgs = [f"msg-{i}".encode() for i in range(6)]
batch = [build_onion(G, [k.h for k in mk], m, rng) for m in msgs]
for n in nodes:
    nxt = None
    for o_ in batch:
        nxt = n.receive(o_) or nxt
    batch = nxt
print("delivered:", batch)
print("all delivered:", sorted(batch) == sorted(msgs))

print("\n== Timing attack on a stop-and-go mix (rate=1, n=400) ==")
print("mean delay | top-1 link accuracy | posterior entropy (bits)")
for md in (0.05, 0.5, 2.0, 10.0, 50.0):
    a, d = simulate_sg_mix(400, 1.0, md, seed=7)
    acc, ent = timing_attack(a, d, md)
    print(f"{md:10.2f} | {acc:19.3f} | {ent:.2f}")

print("\n== Cascade anonymity (n=16 messages, 4 mixes) ==")
for corrupt in (set(), {0, 1}, {0, 1, 2}, {0, 1, 2, 3}):
    print(f"corrupt mixes {sorted(corrupt)}: {batch_mix_cascade_entropy(16, 4, corrupt, 1):.2f} bits")

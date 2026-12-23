import itertools
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oblivious_storage import (  # noqa: E402
    BlockCipher,
    DirectStore,
    IntegrityError,
    LinearScanORAM,
    PathORAM,
    RecursivePositionMap,
    SquareRootORAM,
    UntrustedServer,
    chi_square_uniformity,
    comparator_network,
    frequency_attack,
    markov_attack,
    oblivious_sort,
    recovery_accuracy,
    repeat_distinguisher,
    zipf_distribution,
)


def exercise(oram, operations, seed=1):
    """Random reads and writes checked against a plain dictionary."""
    rng = random.Random(seed)
    model = {}
    for _ in range(operations):
        address = rng.randrange(oram.n)
        if rng.random() < 0.5:
            value = rng.randbytes(oram.block_size)
            oram.write(address, value)
            model[address] = value
        else:
            assert oram.read(address) == model.get(address, bytes(oram.block_size))
    for address in range(oram.n):
        assert oram.read(address) == model.get(address, bytes(oram.block_size))


def test_cipher_round_trip_and_freshness():
    cipher = BlockCipher(b"k" * 32)
    a, b = cipher.encrypt(b"payload", 3), cipher.encrypt(b"payload", 3)
    assert a != b
    assert cipher.decrypt(a, 3) == cipher.decrypt(b, 3) == b"payload"


def test_cipher_rejects_tampering_and_relocation():
    cipher = BlockCipher(b"k" * 32)
    blob = cipher.encrypt(b"payload", 3)
    with pytest.raises(IntegrityError):
        cipher.decrypt(blob, 4)
    with pytest.raises(IntegrityError):
        cipher.decrypt(blob[:-1] + bytes([blob[-1] ^ 1]), 3)


@pytest.mark.parametrize("n", range(1, 11))
def test_network_sorts_all_binary_inputs(n):
    # Zero-one principle: sorting every 0/1 vector implies sorting everything.
    network = list(comparator_network(n))
    for bits in itertools.product((0, 1), repeat=n):
        values = list(bits)
        for i, j in network:
            if values[i] > values[j]:
                values[i], values[j] = values[j], values[i]
        assert values == sorted(bits)


def test_oblivious_sort_trace_is_input_independent():
    traces = []
    for data in ([5, 1, 4, 2, 3, 0, 6], [0, 1, 2, 3, 4, 5, 6]):
        cipher = BlockCipher(b"s" * 32)
        server = UntrustedServer(len(data))
        for i, value in enumerate(data):
            server.write(i, cipher.encrypt(bytes([value]), i))
        server.reset_statistics()
        oblivious_sort(server, cipher, 0, len(data), lambda p: p[0])
        traces.append(list(server.trace))
        out = [cipher.decrypt(server.slots[i], i)[0] for i in range(len(data))]
        assert out == sorted(data)
    assert traces[0] == traces[1]


@pytest.mark.parametrize("scheme", [DirectStore, LinearScanORAM,
                                    SquareRootORAM, PathORAM])
@pytest.mark.parametrize("n", [1, 2, 17])
def test_schemes_behave_like_an_array(scheme, n):
    exercise(scheme(n, 8, seed=4), 150)


def test_recursive_path_oram_is_correct_and_shrinks_client_state():
    inner = RecursivePositionMap(200, fanout=4, threshold=8, seed=9,
                                 bucket_size=4)
    oram = PathORAM(200, 8, seed=2, position_map=inner)
    exercise(oram, 300)
    assert oram.client_map_entries <= 8


def test_path_invariant_holds_after_many_accesses():
    oram = PathORAM(64, 4, seed=5, record_trace=False)
    exercise(oram, 400)
    located = set(oram.stash)
    for slot, blob in enumerate(oram.server.slots):
        plain = oram.cipher.decrypt(blob, slot)
        ident = int.from_bytes(plain[:8], "big", signed=True)
        if ident >= 0:
            leaf = int.from_bytes(plain[8:12], "big")
            assert slot // oram.z in oram.path(leaf)
            assert oram.positions.table[ident] == leaf
            assert ident not in located
            located.add(ident)
    assert located == set(range(64))


def test_path_oram_access_cost_is_exactly_one_path():
    oram = PathORAM(100, 8, bucket_size=5)
    oram.write(3, b"x")
    expected = 5 * (oram.height + 1)
    assert (oram.server.reads, oram.server.writes) == (expected, expected)


def test_path_oram_stash_stays_small():
    oram = PathORAM(256, 4, seed=8, record_trace=False)
    for i in range(3000):
        oram.read(i % 256)
    assert max(oram.stash_history) < 30


def test_linear_scan_trace_is_identical_for_any_workload():
    first, second = LinearScanORAM(12, 4), LinearScanORAM(12, 4)
    for _ in range(5):
        first.read(0)
    for i in range(5):
        second.write(i + 3, b"z")
    assert first.server.trace == second.server.trace


def test_square_root_cost_per_access_is_uniform_within_an_epoch():
    oram = SquareRootORAM(36, 4, seed=3)
    writes = []
    for _ in range(oram.s - 1):
        before = oram.server.writes
        oram.read(7)
        writes.append(oram.server.writes - before)
    assert set(writes) == {oram.s}
    oram.read(7)
    assert oram.epochs == 1 and oram.count == 0


def test_path_oram_leaves_look_uniform():
    oram = PathORAM(32, 4, seed=11, record_trace=False)
    for _ in range(3200):
        oram.read(0)
    _, p_value = chi_square_uniformity(oram.leaf_history, oram.leaves)
    assert p_value > 0.01


def test_chi_square_rejects_skewed_samples():
    _, p_value = chi_square_uniformity([0] * 90 + [1] * 10, 2)
    assert p_value < 1e-6


def test_disabling_remap_leaks_repeated_accesses():
    def observe(remap):
        def run(workload, trial):
            oram = PathORAM(64, 4, seed=trial, remap=remap, record_trace=False)
            for address in range(64):
                oram.read(address)
            oram.leaf_history.clear()
            for address in workload:
                oram.read(address)
            return oram.leaf_history
        return run

    assert repeat_distinguisher(observe(False), 64, 16, 20) > 0.9
    assert abs(repeat_distinguisher(observe(True), 64, 16, 20)) < 0.1


def test_frequency_attack_breaks_direct_store():
    prior = zipf_distribution(16, 1.2)
    truth = np.random.default_rng(0).choice(16, 20000, p=prior).tolist()
    store = DirectStore(16, 4, seed=1)
    for address in truth:
        store.read(address)
    observed = [slot for op, slot in store.server.trace if op == "R"]
    guess = frequency_attack(observed, prior)
    assert recovery_accuracy(guess, observed, truth) > 0.8


def test_markov_attack_uses_correlations_that_frequencies_cannot():
    rng = np.random.default_rng(3)
    n = 12
    transition = rng.dirichlet(np.full(n, 0.25), size=n)
    truth = [0]
    for _ in range(6000):
        truth.append(int(rng.choice(n, p=transition[truth[-1]])))
    placement = rng.permutation(n)
    observed = [int(placement[a]) for a in truth]
    guess = markov_attack(observed, transition)
    assert recovery_accuracy(guess, observed, truth) > 0.9


def test_merkle_tree_detects_rollback():
    oram = PathORAM(16, 4, seed=6, verify=True)
    oram.write(1, b"old")
    slots, hashes = list(oram.server.slots), list(oram.hashes)
    oram.write(1, b"new")
    oram.server.slots, oram.hashes = slots, hashes
    with pytest.raises(IntegrityError):
        oram.read(1)


def test_merkle_tree_detects_corruption_and_accepts_honest_server():
    oram = PathORAM(16, 4, seed=6, verify=True)
    exercise(oram, 100)
    oram.server.slots[0] = bytes(len(oram.server.slots[0]))
    with pytest.raises(IntegrityError):
        oram.read(0)


def test_invalid_arguments():
    oram = PathORAM(4, 4)
    with pytest.raises(IndexError):
        oram.read(4)
    with pytest.raises(ValueError):
        oram.write(0, b"too long")

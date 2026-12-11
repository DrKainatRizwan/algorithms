import random

import pytest

from heap_zoo import (BinaryHeap, DAryHeap, EmptyHeapError, FibonacciHeap,
                      PairingHeap, RadixHeap)

FACTORIES = [BinaryHeap, lambda: DAryHeap(4), lambda: DAryHeap(7), PairingHeap, FibonacciHeap, RadixHeap]
IDS = ["binary", "4ary", "7ary", "pairing", "fib", "radix"]
DK = [BinaryHeap, lambda: DAryHeap(4), PairingHeap, FibonacciHeap]
DK_IDS = ["binary", "4ary", "pairing", "fib"]


@pytest.mark.parametrize("mk", FACTORIES, ids=IDS)
def test_sorts_random_keys(mk):
    rng = random.Random(1)
    keys = [rng.randrange(10_000) for _ in range(500)]
    h = mk()
    for k in keys:
        h.push(k, k)
    assert len(h) == 500
    out = [h.pop() for _ in range(500)]
    assert [k for k, _ in out] == sorted(keys)
    assert all(k == v for k, v in out)
    assert not h


@pytest.mark.parametrize("mk", FACTORIES, ids=IDS)
def test_empty_errors(mk):
    h = mk()
    with pytest.raises(EmptyHeapError):
        h.pop()
    with pytest.raises(EmptyHeapError):
        h.peek()


@pytest.mark.parametrize("mk", FACTORIES, ids=IDS)
def test_peek_matches_pop_and_duplicates(mk):
    h = mk()
    for k in [5, 3, 3, 9, 3]:
        h.push(k, "x")
    assert h.peek()[0] == 3
    assert [h.pop()[0] for _ in range(5)] == [3, 3, 3, 5, 9]


@pytest.mark.parametrize("mk", DK, ids=DK_IDS)
def test_decrease_key_random_against_model(mk):
    rng = random.Random(7)
    h = mk()
    model, handles = {}, {}
    for i in range(300):
        k = rng.randrange(1000, 5000)
        handles[i] = h.push(k, i)
        model[i] = k
    for _ in range(200):
        i = rng.choice(list(model))
        nk = model[i] - rng.randrange(0, 800)
        h.decrease_key(handles[i], nk)
        model[i] = nk
    popped = []
    while h:
        if rng.random() < 0.3 and model:
            pass
        k, v = h.pop()
        assert model.pop(v) == k
        popped.append(k)
    assert popped == sorted(popped) and not model


@pytest.mark.parametrize("mk", DK, ids=DK_IDS)
def test_invariants_under_mixed_workload(mk):
    rng = random.Random(11)
    h = mk()
    live = {}
    ctr = 0
    for step in range(1500):
        r = rng.random()
        if r < 0.45 or not live:
            live[ctr] = (h.push(rng.randrange(10_000), ctr), None)
            ctr += 1
        elif r < 0.75:
            _, v = h.pop()
            live.pop(v)
        else:
            v = rng.choice(list(live))
            hd = live[v][0]
            h.decrease_key(hd, hd.key - rng.randrange(0, 500))
        if step % 50 == 0:
            assert h.is_valid()
        assert len(h) == len(live)
    assert h.is_valid()


@pytest.mark.parametrize("mk", DK, ids=DK_IDS)
def test_decrease_key_rejects_increase_and_dead_handles(mk):
    h = mk()
    a = h.push(10, "a")
    h.push(20, "b")
    with pytest.raises(ValueError):
        h.decrease_key(a, 11)
    h.pop()
    with pytest.raises(ValueError):
        h.decrease_key(a, 1)


def test_decrease_key_becomes_min():
    for mk in DK:
        h = mk()
        hs = [h.push(k, k) for k in (50, 40, 30, 20, 10)]
        h.pop()  # forces structure to form trees
        h.decrease_key(hs[0], 1)
        assert h.pop() == (1, 50)


def test_fibonacci_cascading_cut_keeps_valid():
    h = FibonacciHeap()
    hs = [h.push(i * 10, i) for i in range(64)]
    h.pop()
    for i in range(63, 20, -1):
        h.decrease_key(hs[i], i - 100)
        assert h.is_valid()
    keys = [k for k, _ in h.drain()]
    assert keys == sorted(keys)


def test_fibonacci_degree_bound():
    # a node with degree k has subtree size >= Fibonacci(k+2); log bound on degree
    import math
    rng = random.Random(3)
    h = FibonacciHeap()
    for _ in range(1024):
        h.push(rng.random(), None)
    h.pop()
    root = h._min
    n = len(h)
    phi = (1 + 5 ** 0.5) / 2
    r = root
    while True:
        assert r.degree <= math.log(n + 1, phi) + 1
        r = r.right
        if r is root:
            break


@pytest.mark.parametrize("cls", [PairingHeap, FibonacciHeap])
def test_meld(cls):
    a, b = cls(), cls()
    for k in (5, 1, 9):
        a.push(k)
    for k in (2, 8, 0):
        b.push(k)
    a.meld(b)
    assert len(b) == 0 and len(a) == 6
    assert [k for k, _ in a.drain()] == [0, 1, 2, 5, 8, 9]
    with pytest.raises(ValueError):
        a.meld(a)


def test_dary_delete_and_arity_validation():
    h = DAryHeap(3)
    hs = [h.push(k, k) for k in range(20, 0, -1)]
    h.delete(hs[5])
    h.delete(hs[0])
    assert h.is_valid() and len(h) == 18
    assert [k for k, _ in h.drain()] == sorted(set(range(1, 21)) - {15, 20})
    with pytest.raises(ValueError):
        DAryHeap(1)


def test_radix_monotone_enforced_and_no_decrease_key():
    h = RadixHeap()
    h.push(10)
    h.push(20)
    assert h.pop()[0] == 10
    with pytest.raises(ValueError):
        h.push(5)
    with pytest.raises(ValueError):
        h.push(-1)
    with pytest.raises(NotImplementedError):
        h.decrease_key(None, 1)
    assert not RadixHeap.supports_decrease_key


def test_radix_interleaved_monotone():
    rng = random.Random(5)
    h = RadixHeap()
    last, ref = 0, []
    import heapq
    for _ in range(2000):
        if ref and rng.random() < 0.5:
            k, _ = h.pop()
            assert k == heapq.heappop(ref)
            last = k
        else:
            k = last + rng.randrange(0, 1000)
            h.push(k)
            heapq.heappush(ref, k)
    assert [k for k, _ in h.drain()] == sorted(ref)


def test_comparison_counts_recorded():
    h = BinaryHeap()
    for k in range(100, 0, -1):
        h.push(k)
    h.drain()
    assert h.stats.pushes == 100 and h.stats.pops == 100
    assert h.stats.comparisons >= 100

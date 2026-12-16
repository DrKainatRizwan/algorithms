"""Multi-layer hypertree (XMSS^MT-style): trees signing the roots of child trees."""
from __future__ import annotations

from dataclasses import dataclass

from .hashing import prf
from .mss import KeyExhausted, MerkleSigner, MssPublicKey, MssSignature, root_from_signature


@dataclass
class HyperSignature:
    """One MSS signature per layer, bottom (message) layer first."""

    layers: list[MssSignature]
    global_index: int

    def size(self) -> int:
        return sum(s.size() for s in self.layers) + 8


class HyperTreeSigner:
    """Capacity 2**(d*h) signatures while only d trees of height h are live.

    Layer 0 signs messages; layer ``l`` signs the root of the layer ``l-1`` tree
    that contains the leaf used below.  Trees are generated lazily from the
    master seed, so key generation builds one top tree instead of 2**(d*h) leaves.
    """

    def __init__(self, seed: bytes, layers: int = 2, height: int = 3, w: int = 16) -> None:
        if layers < 1:
            raise ValueError("layers must be >= 1")
        self.seed, self.d, self.h, self.w = seed, layers, height, w
        self.pub_seed = prf(seed, 0xB)
        self.counter = 0
        self.capacity = 1 << (layers * height)
        self._cache: dict[tuple[int, int], MerkleSigner] = {}
        self.trees_built = 0
        self._top = self._tree(layers - 1, 0)

    def _tree(self, layer: int, tree: int) -> MerkleSigner:
        key = (layer, tree)
        if key not in self._cache:
            self._cache[key] = MerkleSigner(self.seed, self.h, self.w, layer, tree,
                                            pub_seed=self.pub_seed)
            self.trees_built += 1
        return self._cache[key]

    @property
    def public_key(self) -> MssPublicKey:
        return self._top.public_key

    def sign(self, message: bytes) -> HyperSignature:
        """Sign with the next global index, certifying lower roots upward."""
        if self.counter >= self.capacity:
            raise KeyExhausted("hypertree exhausted")
        idx = self.counter
        self.counter += 1
        mask = (1 << self.h) - 1
        sigs: list[MssSignature] = []
        msg = message
        for layer in range(self.d):
            signer = self._tree(layer, idx >> ((layer + 1) * self.h))
            sigs.append(signer.sign_at((idx >> (layer * self.h)) & mask, msg))
            msg = signer.public_key.root
        return HyperSignature(sigs, idx)


def verify(pk: MssPublicKey, message: bytes, sig: HyperSignature, layers: int,
           height: int) -> bool:
    """Each layer's implied root is the message signed one layer up."""
    if len(sig.layers) != layers or not 0 <= sig.global_index < (1 << (layers * height)):
        return False
    mask = (1 << height) - 1
    msg = message
    for layer, s in enumerate(sig.layers):
        tree = sig.global_index >> ((layer + 1) * height)
        if s.index != (sig.global_index >> (layer * height)) & mask:
            return False
        sub_pk = MssPublicKey(pk.root, pk.pub_seed, height, pk.w)
        root = root_from_signature(sub_pk, msg, s, layer, tree)
        if root is None:
            return False
        msg = root
    return msg == pk.root

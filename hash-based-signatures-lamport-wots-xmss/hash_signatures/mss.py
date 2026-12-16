"""Stateful Merkle Signature Scheme (XMSS-like) built from WOTS leaves."""
from __future__ import annotations

from dataclasses import dataclass

from .hashing import N, leaf_hash, prf, sha256
from .merkle import MerkleTree, root_from_path
from .wots import Wots, WotsParams, public_key_from_signature


class KeyExhausted(RuntimeError):
    """Raised when all one-time keys of a stateful signer were consumed."""


@dataclass
class MssSignature:
    """Leaf index, WOTS signature and authentication path."""

    index: int
    wots_sig: list[bytes]
    auth_path: list[bytes]

    def size(self) -> int:
        return N * (len(self.wots_sig) + len(self.auth_path)) + 4


@dataclass(frozen=True)
class MssPublicKey:
    root: bytes
    pub_seed: bytes
    height: int
    w: int


class MerkleSigner:
    """Signer with 2**height one-time keys; the index is the secret state."""

    def __init__(self, seed: bytes, height: int = 4, w: int = 16, layer: int = 0,
                 tree: int = 0, pub_seed: bytes | None = None) -> None:
        if height < 1:
            raise ValueError("height must be >= 1")
        self.height, self.params = height, WotsParams(w)
        self.layer, self.tree = layer, tree
        self.sk_seed = prf(seed, 0xA)
        self.pub_seed = pub_seed if pub_seed is not None else prf(seed, 0xB)
        self.next_index = 0
        leaves = [self._leaf(i) for i in range(1 << height)]
        self.tree_obj = MerkleTree(leaves, self.pub_seed)

    def _wots(self, i: int) -> Wots:
        return Wots(self.sk_seed, self.pub_seed, (self.layer, self.tree, i), self.params)

    def _leaf(self, i: int) -> bytes:
        return leaf_hash(self._wots(i).public_key(), self.pub_seed, i)

    @property
    def public_key(self) -> MssPublicKey:
        return MssPublicKey(self.tree_obj.root, self.pub_seed, self.height, self.params.w)

    @property
    def remaining(self) -> int:
        return (1 << self.height) - self.next_index

    def sign(self, message: bytes) -> MssSignature:
        """Sign with the next unused leaf and advance the state."""
        if self.remaining <= 0:
            raise KeyExhausted("all one-time keys used")
        i = self.next_index
        self.next_index += 1  # state update before releasing the signature
        return self.sign_at(i, message)

    def sign_at(self, index: int, message: bytes) -> MssSignature:
        """Sign with an explicit leaf (caller guarantees one-time use, as in a hypertree)."""
        return MssSignature(index, self._wots(index).sign(message),
                            self.tree_obj.auth_path(index))


def root_from_signature(pk: MssPublicKey, message: bytes, sig: MssSignature, layer: int = 0,
                        tree: int = 0) -> bytes | None:
    """Root implied by a signature (``None`` if malformed)."""
    if not 0 <= sig.index < (1 << pk.height) or len(sig.auth_path) != pk.height:
        return None
    wpk = public_key_from_signature(sig.wots_sig, message, pk.pub_seed,
                                    (layer, tree, sig.index), WotsParams(pk.w))
    if wpk is None:
        return None
    leaf = leaf_hash(wpk, pk.pub_seed, sig.index)
    return root_from_path(leaf, sig.index, sig.auth_path, pk.pub_seed)


def verify(pk: MssPublicKey, message: bytes, sig: MssSignature, layer: int = 0,
           tree: int = 0) -> bool:
    """Verify an MSS signature against the tree root."""
    return root_from_signature(pk, message, sig, layer, tree) == pk.root


def fingerprint(pk: MssPublicKey) -> str:
    """Short hex fingerprint of a public key."""
    return sha256(pk.root, pk.pub_seed).hex()[:16]

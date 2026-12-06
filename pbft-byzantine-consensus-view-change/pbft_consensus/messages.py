"""Protocol messages, digests and a simulated signature scheme.

Signatures are HMAC-SHA256 tags under per-identity secret keys derived from a
shared seed.  The :class:`KeyRing` plays the role of a PKI: anybody can verify
any signature, but a node only receives a :class:`Signer` for its own
identity, so (as in the PBFT system model) faulty nodes cannot forge messages
of correct nodes.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field, fields, replace
from typing import Any, Optional, Union

NULL_DIGEST = hashlib.sha256(b"null-request").hexdigest()
GENESIS_DIGEST = hashlib.sha256(b"genesis-state").hexdigest()

Ident = Union[int, str]


@dataclass(frozen=True)
class Message:
    """Base class: every message carries a detached signature ``sig``."""

    sig: str = field(default="", kw_only=True, compare=False)

    def payload(self) -> bytes:
        """Canonical byte encoding of everything except the signature."""
        items = [(f.name, getattr(self, f.name)) for f in fields(self) if f.name != "sig"]
        return repr((type(self).__name__, items)).encode()

    @property
    def signer_id(self) -> Ident:
        return getattr(self, "sender", None) if hasattr(self, "sender") else getattr(self, "client")


@dataclass(frozen=True)
class Request(Message):
    """Client operation; ``timestamp`` is strictly increasing per client."""

    client: str
    timestamp: int
    op: str


@dataclass(frozen=True)
class Reply(Message):
    view: int
    timestamp: int
    client: str
    result: str
    sender: int


@dataclass(frozen=True)
class PrePrepare(Message):
    view: int
    seq: int
    digest: str
    request: Optional[Request]
    sender: int


@dataclass(frozen=True)
class Prepare(Message):
    view: int
    seq: int
    digest: str
    sender: int


@dataclass(frozen=True)
class Commit(Message):
    view: int
    seq: int
    digest: str
    sender: int


@dataclass(frozen=True)
class Checkpoint(Message):
    seq: int
    digest: str
    sender: int


@dataclass(frozen=True)
class PreparedProof:
    """Evidence that (seq, digest) prepared in ``view``: a pre-prepare and 2f prepares."""

    seq: int
    view: int
    digest: str
    preprepare: PrePrepare
    prepares: tuple[Prepare, ...]


@dataclass(frozen=True)
class ViewChange(Message):
    new_view: int
    stable_seq: int
    checkpoint_proof: tuple[Checkpoint, ...]
    prepared: tuple[PreparedProof, ...]
    sender: int


@dataclass(frozen=True)
class NewView(Message):
    new_view: int
    view_changes: tuple[ViewChange, ...]
    preprepares: tuple[PrePrepare, ...]
    sender: int


@dataclass(frozen=True)
class FetchState(Message):
    seq: int
    sender: int


@dataclass(frozen=True)
class StateReply(Message):
    seq: int
    ops: tuple[Optional[Request], ...]
    sender: int


def digest_of(obj: Any) -> str:
    """SHA-256 hex digest of a message (including signature), string or ``None``."""
    if obj is None:
        return NULL_DIGEST
    data = obj.payload() + obj.sig.encode() if isinstance(obj, Message) else str(obj).encode()
    return hashlib.sha256(data).hexdigest()


def chain_digest(prev: str, request: Optional[Request]) -> str:
    """Hash-chain step used for the replicated state digest."""
    return hashlib.sha256((prev + digest_of(request)).encode()).hexdigest()


class Signer:
    """Capability to sign as exactly one identity."""

    def __init__(self, ring: "KeyRing", ident: Ident):
        self._ring = ring
        self.ident = ident

    def sign(self, msg: Message):
        return self._ring._sign(self.ident, msg)


class KeyRing:
    """Simulated public-key infrastructure."""

    def __init__(self, seed: int = 0):
        self._seed = seed

    def _key(self, ident: Ident) -> bytes:
        return hashlib.sha256(f"{self._seed}|{ident!r}".encode()).digest()

    def _tag(self, ident: Ident, msg: Message) -> str:
        return hmac.new(self._key(ident), msg.payload(), hashlib.sha256).hexdigest()[:32]

    def _sign(self, ident: Ident, msg: Message):
        return replace(msg, sig=self._tag(ident, msg))

    def signer(self, ident: Ident) -> Signer:
        return Signer(self, ident)

    def verify(self, msg: Message) -> bool:
        """True iff ``msg.sig`` is a valid signature by ``msg.signer_id``."""
        return bool(msg.sig) and hmac.compare_digest(msg.sig, self._tag(msg.signer_id, msg))

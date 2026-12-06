"""Byzantine replica behaviours used for fault injection.

Each class overrides one of the protocol hooks in :class:`Replica`.  Faulty
nodes still cannot forge signatures of other identities.
"""
from __future__ import annotations

from .messages import PrePrepare, Request, digest_of
from .replica import Replica


class MutePrimary(Replica):
    """Behaves honestly as a backup, but silently drops every request as primary."""

    def _hook_propose(self, request: Request) -> None:
        return


class EquivocatingPrimary(Replica):
    """Sends conflicting pre-prepares for the same sequence number to two halves.

    One half is offered the real client request, the other a request signed by
    a client identity (``mallory``) whose key the faulty node controls.
    """

    def _hook_propose(self, request: Request) -> None:
        seq = self.next_seq
        self.next_seq += 1
        mallory = self.ring.signer("mallory")
        evil = mallory.sign(Request("mallory", seq, "set evil 1"))
        backups = [r for r in range(self.n) if r != self.rid]
        half = len(backups) // 2
        for group, req in ((backups[:half], request), (backups[half:], evil)):
            pp = self.signer.sign(PrePrepare(self.view, seq, digest_of(req), req, self.rid))
            for r in group:
                self.net.send(self.rid, r, pp)


class LyingReplica(Replica):
    """Follows the protocol but returns corrupted results to clients."""

    def _hook_result(self, result: str) -> str:
        return "forged-" + result


class BadVoteReplica(Replica):
    """Votes (prepare/commit) for a bogus digest instead of the proposed one."""

    def _hook_vote_digest(self, digest: str) -> str:
        return "00" * 32


BEHAVIOURS = {
    "mute_primary": MutePrimary,
    "equivocating_primary": EquivocatingPrimary,
    "lying": LyingReplica,
    "bad_votes": BadVoteReplica,
}

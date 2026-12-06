"""A PBFT replica: normal-case ordering, checkpoints, view change, state transfer.

Follows Castro & Liskov (OSDI '99 / TOCS 2002) with signed messages, so view
change and new-view messages carry verifiable certificates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .messages import (
    GENESIS_DIGEST, NULL_DIGEST, Checkpoint, Commit, FetchState, KeyRing, Message,
    NewView, PrePrepare, Prepare, PreparedProof, Reply, Request, Signer, StateReply,
    ViewChange, chain_digest, digest_of,
)
from .network import EventLoop, Network, Timer


@dataclass
class PBFTConfig:
    """Protocol parameters (times are virtual seconds)."""

    checkpoint_interval: int = 10
    window: int = 40
    request_timeout: float = 0.5
    max_backoff_exp: int = 6


class KVStore:
    """Deterministic replicated state machine: a tiny key-value store."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def apply(self, op: str) -> str:
        parts = op.split()
        if not parts:
            return "ERR"
        cmd = parts[0]
        if cmd == "set" and len(parts) == 3:
            self.data[parts[1]] = parts[2]
            return "OK"
        if cmd == "get" and len(parts) == 2:
            return self.data.get(parts[1], "nil")
        if cmd == "incr" and len(parts) == 2:
            value = int(self.data.get(parts[1], "0")) + 1
            self.data[parts[1]] = str(value)
            return str(value)
        if cmd == "append" and len(parts) == 3:
            self.data[parts[1]] = self.data.get(parts[1], "") + parts[2]
            return self.data[parts[1]]
        return "ERR"


@dataclass
class Slot:
    """Per-(view, seq) message log."""

    view: int
    seq: int
    preprepare: Optional[PrePrepare] = None
    prepares: dict[int, Prepare] = field(default_factory=dict)
    commits: dict[int, Commit] = field(default_factory=dict)
    commit_sent: bool = False


def primary_of(view: int, n: int) -> int:
    return view % n


class Replica:
    """One PBFT replica.  Byzantine variants subclass and override the ``_hook`` methods."""

    def __init__(self, rid: int, n: int, net: Network, loop: EventLoop, ring: KeyRing,
                 config: Optional[PBFTConfig] = None):
        self.rid, self.n = rid, n
        self.f = (n - 1) // 3
        self.quorum = 2 * self.f + 1
        self.net, self.loop, self.ring = net, loop, ring
        self.signer: Signer = ring.signer(rid)
        self.cfg = config or PBFTConfig()
        net.register(rid, self)

        self.crashed = False
        self.view = 0
        self.in_view_change = False
        self.low = 0                      # stable checkpoint sequence number
        self.stable_proof: tuple[Checkpoint, ...] = ()
        self.next_seq = 1                 # next sequence number (primary only)
        self.slots: dict[tuple[int, int], Slot] = {}
        self.committed: dict[int, Optional[Request]] = {}
        self.last_exec = 0
        self.executed: list[Optional[Request]] = []
        self.chain: list[str] = [GENESIS_DIGEST]
        self.app = KVStore()
        self.last_reply: dict[str, tuple[int, str]] = {}
        self.checkpoints: dict[int, dict[int, Checkpoint]] = {}
        self.pending: dict[tuple[str, int], Request] = {}
        self.assigned: set[tuple[str, int]] = set()
        self.backlog: list[Request] = []
        self.view_changes: dict[int, dict[int, ViewChange]] = {}
        self.new_view_sent: set[int] = set()
        self.vc_attempts = 0
        self.timer: Optional[Timer] = None
        self.fetch_target: Optional[tuple[int, str]] = None
        self._stable_candidate: tuple[Checkpoint, ...] = ()
        self.view_changes_started = 0
        self.future: list[Message] = []   # normal-case messages for a view not yet entered

    # ------------------------------------------------------------------ utils
    def primary(self, view: Optional[int] = None) -> int:
        return primary_of(self.view if view is None else view, self.n)

    @property
    def is_primary(self) -> bool:
        return self.primary() == self.rid and not self.in_view_change

    def _multicast(self, msg: Message) -> None:
        for r in range(self.n):
            if r != self.rid:
                self.net.send(self.rid, r, msg)

    def _slot(self, view: int, seq: int) -> Slot:
        return self.slots.setdefault((view, seq), Slot(view, seq))

    def crash(self) -> None:
        self.crashed = True
        self._cancel_timer()

    # --------------------------------------------------------------- dispatch
    def receive(self, msg: Message) -> None:
        if self.crashed or not self.ring.verify(msg):
            return
        handler = {
            Request: self._on_request, PrePrepare: self._on_preprepare,
            Prepare: self._on_prepare, Commit: self._on_commit,
            Checkpoint: self._on_checkpoint, ViewChange: self._on_view_change,
            NewView: self._on_new_view, FetchState: self._on_fetch_state,
            StateReply: self._on_state_reply,
        }.get(type(msg))
        if handler is not None:
            if self._is_future(msg):
                if len(self.future) < 4096:
                    self.future.append(msg)
                return
            handler(msg)

    def _is_future(self, msg: Message) -> bool:
        """Normal-case messages for a view we have not installed yet are buffered."""
        if not isinstance(msg, (PrePrepare, Prepare, Commit)):
            return False
        return msg.view > self.view or (msg.view == self.view and self.in_view_change)

    # ---------------------------------------------------------------- hooks
    def _hook_result(self, result: str) -> str:
        return result

    def _hook_vote_digest(self, digest: str) -> str:
        return digest

    def _hook_propose(self, request: Request) -> None:
        """Primary assigns the next sequence number to ``request``."""
        if self.next_seq > self.low + self.cfg.window:
            self.backlog.append(request)
            return
        seq = self.next_seq
        self.next_seq += 1
        pp = self.signer.sign(PrePrepare(self.view, seq, digest_of(request), request, self.rid))
        self._multicast(pp)
        self._accept_preprepare(pp, from_new_view=False)

    # ---------------------------------------------------------- client path
    def _on_request(self, req: Request) -> None:
        last = self.last_reply.get(req.client)
        if last is not None and req.timestamp <= last[0]:
            if req.timestamp == last[0]:
                self._send_reply(req.client, req.timestamp, last[1])
            return
        key = (req.client, req.timestamp)
        if key not in self.pending:
            self.pending[key] = req
        if self.in_view_change:
            return
        if self.is_primary:
            if key not in self.assigned:
                self.assigned.add(key)
                self._hook_propose(req)
        else:
            self.net.send(self.rid, self.primary(), req)
            self._ensure_timer()

    def _send_reply(self, client: str, timestamp: int, result: str) -> None:
        reply = self.signer.sign(Reply(self.view, timestamp, client, self._hook_result(result), self.rid))
        self.net.send(self.rid, client, reply)

    # ------------------------------------------------------------- timers
    def _cancel_timer(self) -> None:
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _ensure_timer(self) -> None:
        if self.timer is None and not self.in_view_change and self.pending:
            self.timer = self.loop.schedule(self.cfg.request_timeout, self._on_request_timeout)

    def _on_request_timeout(self) -> None:
        self.timer = None
        if not self.crashed and self.pending and not self.in_view_change:
            self._start_view_change(self.view + 1)

    def _vc_timeout(self) -> float:
        return self.cfg.request_timeout * 2 ** min(self.vc_attempts, self.cfg.max_backoff_exp)

    # ------------------------------------------------------- normal case
    def _valid_request(self, req: Optional[Request], digest: str, allow_null: bool) -> bool:
        if req is None:
            return allow_null and digest == NULL_DIGEST
        return digest == digest_of(req) and self.ring.verify(req)

    def _on_preprepare(self, pp: PrePrepare) -> None:
        if pp.view != self.view or self.in_view_change or pp.sender != self.primary(pp.view):
            return
        if pp.sender == self.rid or not (self.low < pp.seq <= self.low + self.cfg.window):
            return
        if not self._valid_request(pp.request, pp.digest, allow_null=False):
            return
        self._accept_preprepare(pp, from_new_view=False)

    def _accept_preprepare(self, pp: PrePrepare, from_new_view: bool) -> None:
        slot = self._slot(pp.view, pp.seq)
        if slot.preprepare is not None:
            return
        slot.preprepare = pp
        if pp.request is not None:
            self.assigned.add((pp.request.client, pp.request.timestamp))
        if self.rid != self.primary(pp.view):
            vote = self.signer.sign(Prepare(pp.view, pp.seq, self._hook_vote_digest(pp.digest), self.rid))
            slot.prepares[self.rid] = vote
            self._multicast(vote)
        self._advance(slot)

    def _in_window(self, view: int, seq: int) -> bool:
        return (view == self.view and not self.in_view_change
                and self.low < seq <= self.low + self.cfg.window)

    def _on_prepare(self, p: Prepare) -> None:
        if not self._in_window(p.view, p.seq) or p.sender == self.primary(p.view):
            return
        slot = self._slot(p.view, p.seq)
        slot.prepares.setdefault(p.sender, p)
        self._advance(slot)

    def _on_commit(self, c: Commit) -> None:
        if not self._in_window(c.view, c.seq):
            return
        slot = self._slot(c.view, c.seq)
        slot.commits.setdefault(c.sender, c)
        self._advance(slot)

    def _prepared(self, slot: Slot) -> bool:
        pp = slot.preprepare
        if pp is None:
            return False
        matching = sum(1 for s, p in slot.prepares.items()
                       if p.digest == pp.digest and s != self.primary(slot.view))
        return matching >= 2 * self.f

    def _committed_local(self, slot: Slot) -> bool:
        pp = slot.preprepare
        if pp is None or not self._prepared(slot):
            return False
        return sum(1 for c in slot.commits.values() if c.digest == pp.digest) >= self.quorum

    def _advance(self, slot: Slot) -> None:
        pp = slot.preprepare
        if pp is None:
            return
        if not slot.commit_sent and self._prepared(slot):
            slot.commit_sent = True
            vote = self.signer.sign(Commit(pp.view, pp.seq, self._hook_vote_digest(pp.digest), self.rid))
            slot.commits[self.rid] = vote
            self._multicast(vote)
        if pp.seq not in self.committed and pp.seq > self.last_exec and self._committed_local(slot):
            self.committed[pp.seq] = pp.request
            self._try_execute()

    # ----------------------------------------------------------- execution
    def _try_execute(self) -> None:
        while self.last_exec + 1 in self.committed:
            seq = self.last_exec + 1
            self._execute(seq, self.committed[seq], reply=True)
            if seq % self.cfg.checkpoint_interval == 0:
                cp = self.signer.sign(Checkpoint(seq, self.chain[seq], self.rid))
                self.checkpoints.setdefault(seq, {})[self.rid] = cp
                self._multicast(cp)
                self._check_stable(seq)

    def _execute(self, seq: int, req: Optional[Request], reply: bool) -> None:
        self.executed.append(req)
        self.chain.append(chain_digest(self.chain[-1], req))
        self.last_exec = seq
        if req is not None:
            last = self.last_reply.get(req.client)
            if last is None or req.timestamp > last[0]:
                result = self.app.apply(req.op)
                self.last_reply[req.client] = (req.timestamp, result)
                if reply:
                    self._send_reply(req.client, req.timestamp, result)
            self.pending.pop((req.client, req.timestamp), None)
        if reply:
            self.vc_attempts = 0
            self._cancel_timer()
            self._ensure_timer()

    # --------------------------------------------------------- checkpoints
    def _on_checkpoint(self, cp: Checkpoint) -> None:
        if cp.seq <= self.low or cp.seq % self.cfg.checkpoint_interval:
            return
        self.checkpoints.setdefault(cp.seq, {}).setdefault(cp.sender, cp)
        self._check_stable(cp.seq)

    def _check_stable(self, seq: int) -> None:
        if seq <= self.low:
            return
        by_digest: dict[str, list[Checkpoint]] = {}
        for cp in self.checkpoints.get(seq, {}).values():
            by_digest.setdefault(cp.digest, []).append(cp)
        for digest, cps in by_digest.items():
            if len(cps) >= self.quorum:
                self._adopt_stable(seq, digest, tuple(cps[: self.quorum]))
                return

    def _adopt_stable(self, seq: int, digest: str, proof: tuple[Checkpoint, ...]) -> None:
        if seq <= self.low:
            return
        if self.last_exec >= seq:
            if self.chain[seq] == digest:
                self._make_stable(seq, proof)
            return
        # Behind the group: fetch the state behind the certified digest.
        if self.fetch_target is None or self.fetch_target[0] < seq:
            self.fetch_target = (seq, digest)
            self._stable_candidate = proof
            asked = [c.sender for c in proof if c.sender != self.rid][: self.f + 1]
            for r in asked:
                self.net.send(self.rid, r, self.signer.sign(FetchState(seq, self.rid)))

    def _make_stable(self, seq: int, proof: tuple[Checkpoint, ...]) -> None:
        self.low = seq
        self.stable_proof = proof
        self.slots = {k: s for k, s in self.slots.items() if k[1] > seq}
        self.committed = {k: v for k, v in self.committed.items() if k > seq}
        self.checkpoints = {k: v for k, v in self.checkpoints.items() if k >= seq}
        self.next_seq = max(self.next_seq, seq + 1)
        backlog, self.backlog = self.backlog, []
        if self.is_primary:
            for req in backlog:
                self._hook_propose(req)

    def _on_fetch_state(self, msg: FetchState) -> None:
        if msg.seq <= self.last_exec and msg.seq % self.cfg.checkpoint_interval == 0:
            reply = self.signer.sign(StateReply(msg.seq, tuple(self.executed[: msg.seq]), self.rid))
            self.net.send(self.rid, msg.sender, reply)

    def _on_state_reply(self, msg: StateReply) -> None:
        if self.fetch_target is None or msg.seq != self.fetch_target[0] or msg.seq <= self.last_exec:
            return
        seq, digest = self.fetch_target
        if len(msg.ops) != seq:
            return
        chain = [GENESIS_DIGEST]
        for op in msg.ops:
            if op is not None and not self.ring.verify(op):
                return
            chain.append(chain_digest(chain[-1], op))
        if chain[-1] != digest:
            return
        self.executed, self.chain, self.last_exec = [], [GENESIS_DIGEST], 0
        self.app, self.last_reply = KVStore(), {}
        for i, op in enumerate(msg.ops, start=1):
            self._execute(i, op, reply=False)
        self.fetch_target = None
        self._make_stable(seq, self._stable_candidate)
        self._try_execute()

    # --------------------------------------------------------- view change
    def _valid_checkpoint_proof(self, seq: int, proof: tuple[Checkpoint, ...]) -> bool:
        if seq == 0:
            return True
        senders = {c.sender for c in proof}
        if len(senders) < self.quorum or len(senders) != len(proof):
            return False
        return (len({c.digest for c in proof}) == 1
                and all(c.seq == seq and self.ring.verify(c) for c in proof))

    def _valid_prepared(self, pr: PreparedProof) -> bool:
        pp = pr.preprepare
        if (pp.view != pr.view or pp.seq != pr.seq or pp.digest != pr.digest
                or pp.sender != self.primary(pr.view) or not self.ring.verify(pp)
                or not self._valid_request(pp.request, pp.digest, allow_null=True)):
            return False
        senders = {p.sender for p in pr.prepares}
        if len(senders) < 2 * self.f or len(senders) != len(pr.prepares):
            return False
        return all(p.view == pr.view and p.seq == pr.seq and p.digest == pr.digest
                   and p.sender != pp.sender and self.ring.verify(p) for p in pr.prepares)

    def _valid_view_change(self, vc: ViewChange) -> bool:
        if not self.ring.verify(vc) or not self._valid_checkpoint_proof(vc.stable_seq, vc.checkpoint_proof):
            return False
        for pr in vc.prepared:
            if not (vc.stable_seq < pr.seq <= vc.stable_seq + self.cfg.window) or pr.view >= vc.new_view:
                return False
            if not self._valid_prepared(pr):
                return False
        return True

    def _prepared_proofs(self) -> tuple[PreparedProof, ...]:
        best: dict[int, PreparedProof] = {}
        for (view, seq), slot in self.slots.items():
            if seq <= self.low or not self._prepared(slot):
                continue
            pp = slot.preprepare
            assert pp is not None
            prepares = tuple(p for s, p in sorted(slot.prepares.items())
                             if p.digest == pp.digest and s != self.primary(view))[: 2 * self.f]
            if seq not in best or best[seq].view < view:
                best[seq] = PreparedProof(seq, view, pp.digest, pp, prepares)
        return tuple(best[s] for s in sorted(best))

    def _start_view_change(self, new_view: int) -> None:
        if new_view <= self.view and self.in_view_change:
            return
        if new_view <= self.view:
            new_view = self.view + 1
        self.view, self.in_view_change = new_view, True
        self.view_changes_started += 1
        self._cancel_timer()
        vc = self.signer.sign(ViewChange(new_view, self.low, self.stable_proof,
                                         self._prepared_proofs(), self.rid))
        self.view_changes.setdefault(new_view, {})[self.rid] = vc
        self._multicast(vc)
        self.vc_attempts += 1
        timeout = self._vc_timeout()
        self.timer = self.loop.schedule(timeout, lambda v=new_view: self._on_vc_timeout(v))
        self._maybe_send_new_view()

    def _on_vc_timeout(self, view: int) -> None:
        self.timer = None
        if not self.crashed and self.in_view_change and self.view == view:
            self._start_view_change(view + 1)

    def _on_view_change(self, vc: ViewChange) -> None:
        if vc.new_view < self.view or (vc.new_view == self.view and not self.in_view_change):
            return
        if vc.sender in self.view_changes.get(vc.new_view, {}) or not self._valid_view_change(vc):
            return
        self.view_changes.setdefault(vc.new_view, {})[vc.sender] = vc
        supporters = {s for w, d in self.view_changes.items() if w > self.view for s in d}
        if len(supporters) >= self.f + 1:
            target = min(w for w, d in self.view_changes.items() if w > self.view and d)
            self._start_view_change(target)
        self._maybe_send_new_view()

    def _compute_o(self, vcs: list[ViewChange]) -> tuple[int, Optional[ViewChange], list[tuple[int, str, Optional[Request]]]]:
        """Derive (min_s, vc holding the best checkpoint, O set) from a view-change quorum."""
        base = max(vcs, key=lambda v: v.stable_seq)
        min_s = base.stable_seq
        best: dict[int, PreparedProof] = {}
        for vc in vcs:
            for pr in vc.prepared:
                if pr.seq > min_s and (pr.seq not in best or best[pr.seq].view < pr.view):
                    best[pr.seq] = pr
        max_s = max(best, default=min_s)
        out: list[tuple[int, str, Optional[Request]]] = []
        for seq in range(min_s + 1, max_s + 1):
            if seq in best:
                out.append((seq, best[seq].digest, best[seq].preprepare.request))
            else:
                out.append((seq, NULL_DIGEST, None))
        return min_s, base, out

    def _maybe_send_new_view(self) -> None:
        v = self.view
        if (not self.in_view_change or self.primary(v) != self.rid or v in self.new_view_sent):
            return
        vcs = [self.view_changes[v][s] for s in sorted(self.view_changes.get(v, {}))]
        if len(vcs) < self.quorum:
            return
        vcs = vcs[: self.quorum]
        _, _, o = self._compute_o(vcs)
        pps = tuple(self.signer.sign(PrePrepare(v, s, d, r, self.rid)) for s, d, r in o)
        nv = self.signer.sign(NewView(v, tuple(vcs), pps, self.rid))
        self.new_view_sent.add(v)
        self._multicast(nv)
        self._enter_view(nv)

    def _on_new_view(self, nv: NewView) -> None:
        if nv.new_view < self.view or (nv.new_view == self.view and not self.in_view_change):
            return
        if nv.sender != self.primary(nv.new_view) or nv.sender == self.rid:
            return
        vcs = list(nv.view_changes)
        if len({v.sender for v in vcs}) < self.quorum or len({v.sender for v in vcs}) != len(vcs):
            return
        if any(v.new_view != nv.new_view or not self._valid_view_change(v) for v in vcs):
            return
        _, _, o = self._compute_o(vcs)
        if len(o) != len(nv.preprepares):
            return
        for (seq, digest, req), pp in zip(o, nv.preprepares):
            if (pp.seq, pp.digest, pp.request, pp.view, pp.sender) != (seq, digest, req, nv.new_view, nv.sender) \
                    or not self.ring.verify(pp):
                return
        self._enter_view(nv)

    def _enter_view(self, nv: NewView) -> None:
        self.view, self.in_view_change = nv.new_view, False
        self._cancel_timer()
        self.view_changes = {w: d for w, d in self.view_changes.items() if w > nv.new_view}
        self.assigned = set()
        self.backlog = []
        replay = [m for m in self.future if m.view >= nv.new_view]
        self.future = [m for m in replay if m.view > nv.new_view]
        replay = [m for m in replay if m.view == nv.new_view]
        min_s, base, o = self._compute_o(list(nv.view_changes))
        if base is not None and min_s > self.low and base.checkpoint_proof:
            self._adopt_stable(min_s, base.checkpoint_proof[0].digest, base.checkpoint_proof)
        for pp in nv.preprepares:
            self._accept_preprepare(pp, from_new_view=True)
        self.next_seq = max([self.low + 1, min_s + 1] + [pp.seq + 1 for pp in nv.preprepares])
        if self.primary() == self.rid:
            for key, req in sorted(self.pending.items()):
                if key not in self.assigned:
                    self.assigned.add(key)
                    self._hook_propose(req)
        else:
            for req in self.pending.values():
                self.net.send(self.rid, self.primary(), req)
            self._ensure_timer()
        for m in replay:
            self.receive(m)

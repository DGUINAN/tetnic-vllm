# SPDX-License-Identifier: Apache-2.0
"""Conversation cache for the KV host tier (FLASHNEXT-LONGCTX step 4; Strata's prompt checkpoints and conversation
parking, by intent).

With VLLM_STRATA_KV_HOST_RESIDENT vLLM's prefix cache is off (it cannot see K/V in host RAM), so every chat turn
would read the whole history again. One seat serves one request at a time, and its streamed K/V, its pooled indexer
keys and the drafter's K/V are indexed by position: what a request wrote below position p is still valid for a later
prompt that starts with the same p tokens. What those pools cannot give back is the recurrent state at p (GDN conv +
ssm, the indexer's partial block, the PLE history and n-gram, the drafter's pending row). A checkpoint is that state
in pinned host RAM (~0.1 GB):

  * one after every computed prompt chunk (pending); the request's first decode step promotes it, so each turn's
    prompt end is kept (in a chat the next prompt starts with it);
  * one every VLLM_STRATA_CONV_EVERY prompt tokens (default 16384), so an edit far back resumes near it;
  * at most VLLM_STRATA_CONV_CKPTS (default 6) per conversation: the oldest (the system prompt) and the newest stay,
    the one whose removal leaves the smallest gap goes.

Parking (several conversations, e.g. two clients or sub-agents taking turns): when a request does not continue the
live conversation, the live one is parked first: its K/V cells up to its last checkpoint (host copy, all streamed
layers), the pooled indexer rows, the drafter's K/V, its tokens and checkpoints go to host RAM (budget
VLLM_STRATA_CONV_PARK_MIB, default 65536; VLLM_STRATA_CONV_PARK_SLOTS, default 32 (as Strata on xeon-ai-2); least recently used out first;
conversations under VLLM_STRATA_CONV_PARK_MIN tokens, default 1024, are not parked). A request that continues a
parked conversation further than the live one brings it back into the seat.

The choice is made once per request from its whole prompt (the V2 runner's token rows, via strata_note_batch): the
reuse of a conversation is its largest checkpoint at or below where the prompt and its tokens part, and below the
prompt's last token. Prompt chunks wholly before that point are skipped (vLLM schedules them; nothing is computed);
the chunk holding it restores the checkpoint and computes from there. The residency map is reset at a restore.

VLLM_STRATA_CONV_CACHE=0 turns it off (every request starts from zero, the step-3 behaviour).
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

ON = os.environ.get("VLLM_STRATA_CONV_CACHE", "1") == "1"
N_CKPT = int(os.environ.get("VLLM_STRATA_CONV_CKPTS", "6"))
EVERY = int(os.environ.get("VLLM_STRATA_CONV_EVERY", "16384"))
PARK_MIB = int(os.environ.get("VLLM_STRATA_CONV_PARK_MIB", "65536"))
PARK_SLOTS = int(os.environ.get("VLLM_STRATA_CONV_PARK_SLOTS", "32"))
PARK_MIN = int(os.environ.get("VLLM_STRATA_CONV_PARK_MIN", "1024"))
LOG = os.environ.get("VLLM_STRATA_CONV_LOG", "1") == "1"


def _match(a: np.ndarray, b: np.ndarray) -> int:
    """Length of the common prefix of two token arrays."""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    eq = a[:n] == b[:n]
    return n if eq.all() else int(np.argmin(eq))


class _Snap:
    """Pinned host copies of the seat's recurrent state at position pos."""

    def __init__(self, rs, ratio: int):
        pin = lambda t: torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)  # noqa: E731
        self.gdn = {l: {"conv": pin(s["conv"]), "ssm": pin(s["ssm"])} for l, s in rs.gdn.items()}
        self.qsa = {l: {k: pin(s[k]) for k in ("tail", "dead", "block_pos")} | {"prow": pin(s["pooled"][0])}
                    for l, s in rs.qsa.items()}
        self.ple_hist = pin(rs.ple_hist)
        self.ratio = ratio
        self.pos = -1
        self.ple_prev = (-1, -1)
        self.tail = None  # (residual row on the CPU, cell) of the drafter's pending row

    def take(self, rs, pos: int, ple_prev, tail):
        for l, s in rs.gdn.items():
            self.gdn[l]["conv"].copy_(s["conv"], non_blocking=True)
            self.gdn[l]["ssm"].copy_(s["ssm"], non_blocking=True)
        b = pos // self.ratio
        for l, s in rs.qsa.items():
            for k in ("tail", "dead", "block_pos"):
                self.qsa[l][k].copy_(s[k], non_blocking=True)
            self.qsa[l]["prow"].copy_(s["pooled"][b], non_blocking=True)
        self.ple_hist.copy_(rs.ple_hist, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        self.pos, self.ple_prev = pos, tuple(ple_prev)
        self.tail = None if tail is None else (tail[0].detach().to("cpu"), int(tail[1]))

    def give(self, rs):
        for l, s in rs.gdn.items():
            s["conv"].copy_(self.gdn[l]["conv"], non_blocking=True)
            s["ssm"].copy_(self.gdn[l]["ssm"], non_blocking=True)
        b = self.pos // self.ratio
        for l, s in rs.qsa.items():
            for k in ("tail", "dead", "block_pos"):
                s[k].copy_(self.qsa[l][k], non_blocking=True)
            s["pooled"][b].copy_(self.qsa[l]["prow"], non_blocking=True)
        rs.ple_hist.copy_(self.ple_hist, non_blocking=True)


class _Conv:
    """One conversation's tokens and checkpoints (the live one also has its K/V in the seat's pools)."""

    def __init__(self, max_len: int):
        self.hist = np.full(max_len + 8, -1, dtype=np.int64)
        self.end = 0
        self.ckpts: list[_Snap] = []
        self.parked = None  # a parked conversation: its K/V etc. (see ConvCache._park)
        self.cells = 0
        self.bytes = 0
        self.used = time.monotonic()

    def reuse(self, P: np.ndarray, last: int) -> tuple[int, _Snap | None, int]:
        m = _match(P, self.hist[:self.end])
        best = max((c for c in self.ckpts if c.pos <= min(m, last)), key=lambda c: c.pos, default=None)
        return (best.pos if best else 0), best, m


class ConvCache:
    def __init__(self, model, max_len: int):
        self.m = model
        self.max_len = max_len
        self.live = _Conv(max_len)
        self.parked: list[_Conv] = []
        self.pending: _Snap | None = None
        self.spare: list[_Snap] = []
        self.ratio = None
        self.req = None
        self.done_reused: list[int] = []  # reused prompt tokens of each prompt finished this step (runner takes)
        self.stats = {"requests": 0, "resumed": 0, "tokens_computed": 0, "tokens_reused": 0, "parks": 0,
                      "unparks": 0, "evictions": 0}

    # ---------------------------------------------------------------- snapshots
    def _snap(self, rs) -> _Snap:
        return self.spare.pop() if self.spare else _Snap(rs, self.ratio)

    def _take(self, rs, pos, s_ple):
        if self.pending is None:
            self.pending = self._snap(rs)
        self.pending.take(rs, pos, self.m._ple_prev.get(s_ple, (-1, -1)), self.m._mtp_tail.get(s_ple))

    def _promote(self):
        p, cv = self.pending, self.live
        if p is None or p.pos <= 0 or any(c.pos == p.pos for c in cv.ckpts):
            return
        cv.ckpts.append(p)
        cv.ckpts.sort(key=lambda c: c.pos)
        self.pending = None
        while len(cv.ckpts) > max(N_CKPT, 2):
            gaps = [cv.ckpts[i + 1].pos - cv.ckpts[i - 1].pos for i in range(1, len(cv.ckpts) - 1)]
            self.spare.append(cv.ckpts.pop(1 + int(np.argmin(gaps))))

    def _restore(self, rs, ck: _Snap, s_ple):
        ck.give(rs)
        rs.ple_prev = ck.ple_prev
        self.m._ple_prev[s_ple] = ck.ple_prev
        self.m._win.pop(s_ple, None)
        self.m._mtp_tail.pop(s_ple, None)
        if ck.tail is not None:
            self.m._mtp_tail[s_ple] = (ck.tail[0].to(rs.ple_hist.device), ck.tail[1])
        for st in self.m.kvs.values():
            self.m.r.ops.kv_stream_reset(st["table"], st["map"], st["n_slots"])

    # ---------------------------------------------------------------- parking
    def _pools(self):
        """Every position-indexed pool of the seat as (tensor, elements per 4-cell page, on the GPU?)."""
        out = []
        for st in self.m.kvs.values():
            hk = st["host"]
            n_pages = st["table"].numel()
            for t in hk:
                out.append((t, t.numel() // n_pages, False))
        mtp = getattr(self.m, "mtp", None)
        if mtp is not None:
            n_pages = mtp.kv["table"].numel()
            for k in ("k_q", "v_q", "k_s", "v_s"):
                t = mtp.kv[k]
                out.append((t, t.numel() // n_pages, True))
        return out

    def _park(self):
        """Move the live conversation (up to its last checkpoint) into host RAM; the seat is then free."""
        cv = self.live
        L = max((c.pos for c in cv.ckpts), default=0)
        self.live = _Conv(self.max_len)
        if L < PARK_MIN:
            self.spare += cv.ckpts
            return
        pages = -(-L // 4)
        blobs = []
        nbytes = 0
        for t, per, _gpu in self._pools():
            n = pages * per
            blobs.append(t[:n].to("cpu", copy=True))
            nbytes += n * t.element_size()
        rows = L // self.ratio + 2
        pooled = [st["pooled"][:rows].to("cpu", copy=True) for st in self.m.kvs.values()]
        nbytes += sum(p.numel() * 4 for p in pooled)
        budget = PARK_MIB << 20
        if nbytes > budget:
            self.spare += cv.ckpts
            return
        while self.parked and (len(self.parked) >= PARK_SLOTS or
                               sum(p.bytes for p in self.parked) + nbytes > budget):
            old = min(self.parked, key=lambda p: p.used)
            self.parked.remove(old)
            self.spare += old.ckpts
            self.stats["evictions"] += 1
        cv.hist = cv.hist[:L].copy()
        cv.end = L
        cv.ckpts = [c for c in cv.ckpts if c.pos <= L]
        cv.parked = (blobs, pooled)
        cv.cells, cv.bytes, cv.used = L, nbytes, time.monotonic()
        self.parked.append(cv)
        self.stats["parks"] += 1
        if LOG:
            print(f"[strata conv] parked a conversation of {L} tokens ({nbytes / 2**20:.0f} MiB; {len(self.parked)} "
                  f"parked, {sum(p.bytes for p in self.parked) / 2**30:.2f} GiB)", flush=True)

    def _unpark(self, cv: _Conv):
        """Bring a parked conversation back into the seat's pools; it becomes the live one."""
        blobs, pooled = cv.parked
        for (t, _per, _gpu), b in zip(self._pools(), blobs):
            t[:b.numel()].copy_(b, non_blocking=True)
        for st, p in zip(self.m.kvs.values(), pooled):
            st["pooled"][:p.shape[0]].copy_(p, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        self.parked.remove(cv)
        hist = np.full(self.max_len + 8, -1, dtype=np.int64)
        hist[:cv.end] = cv.hist[:cv.end]
        cv.hist, cv.parked, cv.used = hist, None, time.monotonic()
        self.live = cv
        self.stats["unparks"] += 1
        if LOG:
            print(f"[strata conv] brought back a parked conversation of {cv.end} tokens ({len(self.parked)} still "
                  f"parked)", flush=True)

    # ---------------------------------------------------------------- the prompt path
    def _plan(self, P: np.ndarray, prompt_len: int, rs, s_ple):
        """Once per request: which conversation it continues, and from which checkpoint."""
        last = prompt_len - 1
        live_p, live_ck, live_m = self.live.reuse(P, last)
        best = (live_p, live_ck, live_m, None)
        for cv in self.parked:
            p, ck, m = cv.reuse(P, last)
            if p > best[0]:
                best = (p, ck, m, cv)
        p, ck, m, cv = best
        if cv is not None:  # a parked conversation goes further: park the live one, bring that one back
            self._park()
            self._unpark(cv)
        elif p == 0 and self.live.end > 0:  # a new conversation: keep the live one for later
            self._park()
        cvl = self.live
        # checkpoints past where this prompt leaves the conversation no longer describe it
        keep = [c for c in cvl.ckpts if c.pos <= m]
        self.spare += [c for c in cvl.ckpts if c.pos > m]
        cvl.ckpts = keep
        return p, ck

    def prefill_chunk(self, rs, toks: list[int], s: int, s_ple: int, new: bool, prompt_len: int, compute, zero,
                      full: np.ndarray | None = None, no_reuse: bool = False):
        """One prompt chunk [s, s + len(toks)) of the seat's request (prompt_len tokens; full = the whole prompt).
        compute(rs, toks, p0) runs the prompt path; zero(rs) starts a request from nothing. no_reuse: compute every
        prompt row from position 0 (prompt logprobs need each row's output; a reused chunk has none), still keeping
        the conversation bookkeeping (parking, checkpoints) as for any request."""
        if self.ratio is None:
            self.ratio = self.m.r.idx_block
        e = s + len(toks)
        if new:
            self.stats["requests"] += 1
            if full is not None and len(full) == prompt_len:
                p, ck = self._plan(np.asarray(full, dtype=np.int64), prompt_len, rs, s_ple)
                if no_reuse:
                    p, ck = 0, None
            else:  # no prompt rows from the runner: no reuse, no parking (the step-3 behaviour)
                self.spare += self.live.ckpts
                self.live = _Conv(self.max_len)
                p, ck, full = 0, None, None
            self.req = {"p": p, "ck": ck, "state": -1, "computed": 0, "full": full}
        rq = self.req
        if e <= rq["p"]:  # before the resume point: known, nothing to compute
            self.live.hist[s:e] = toks
            return False
        if rq["state"] < 0:
            if rq["ck"] is not None:
                self._restore(rs, rq["ck"], s_ple)
                p0 = rq["p"]
                seq = [int(x) for x in rq["full"][p0:e]]
                self.stats["resumed"] += 1
            else:
                zero(rs)
                if self.m.mtp is not None:
                    self.m.mtp.reset()
                self.m._win.pop(s_ple, None)
                self.m._mtp_tail.pop(s_ple, None)
                p0, seq = s, toks
        else:
            p0, seq = s, toks
        compute(rs, seq, p0)
        rq["computed"] += len(seq)
        rq["state"] = e
        cv = self.live
        cv.hist[s:e] = toks
        cv.end = e
        self._take(rs, e, s_ple)
        if cv.ckpts and e - cv.ckpts[-1].pos >= EVERY or not cv.ckpts and e >= EVERY:
            self._promote()
        if e >= prompt_len:
            self.stats["tokens_computed"] += rq["computed"]
            self.stats["tokens_reused"] += prompt_len - rq["computed"]
            self.done_reused.append(prompt_len - rq["computed"])
            if LOG:
                print(f"[strata conv] prompt {prompt_len} tokens: computed {rq['computed']}, reused "
                      f"{prompt_len - rq['computed']} (from {rq['p']}) | {self.stats}", flush=True)
        return True

    # ---------------------------------------------------------------- decode
    def decode_rows(self, p0: int, toks: list[int]):
        """A decode row or verify window at p0: the first one of a request keeps its prompt end."""
        if self.req is not None and not self.req.get("decoding"):
            self.req["decoding"] = True
            if self.pending is not None and self.pending.pos == p0:
                self._promote()
        cv = self.live
        cv.hist[p0:p0 + len(toks)] = toks
        if p0 <= cv.end:
            cv.end = p0 + len(toks)

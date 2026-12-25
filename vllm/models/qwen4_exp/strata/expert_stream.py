# SPDX-License-Identifier: Apache-2.0
"""Continuous expert stream for the Flash-Next prompt path (Strata's "stream every expert" walk, src/prefill/prefill.cpp
step 3, ported from its intent).

The per-layer staging ring (prefill.py _staged) starts copying a layer's non-resident experts only when that layer's
MoE begins, so PCIe idles through the attention / GDN / hyper-connection work of every layer: for a 35.8k-token prompt
on the RTX 3060, experts 31 s of 62 s with the link idle ~25 s (prof37, 2026-11-01). Here one copy stream walks EVERY
non-resident expert of EVERY layer in order (layer, expert id) through a byte ring for the whole chunk: a copy is issued
as soon as the bytes it lands in have been read by the compute that used them, so the next layers' experts arrive
while this layer's attention runs. Nearly all experts are routed at a chunk of >= STREAM_MIN tokens, so streaming the
unrouted few costs little. The kernels and their inputs are unchanged (a range reads its experts from ring addresses
instead of staging-ring rows): same output.

The ring is a byte ring (the layers' blobs come in several sizes): item i has a virtual offset v_i (sizes rounded up
to ALIGN, an item never straddles the ring's end), physical offset v_i mod B. It may be copied once every item whose
bytes it overwrites - those with a virtual start before v_i + size - B - has been consumed; the copy stream waits on
the consumption event of the newest such item. Consumption follows the item order (ranges in order, layers in order).
"""

from __future__ import annotations

import bisect

import numpy as np
import torch

ALIGN = 256  # bytes: every expert starts on this boundary (the kernels' vector loads)
EVENT_EVERY = 8  # copies per "copied" event


class ExpertStream:
    def __init__(self, store, buf: torch.Tensor, copy_stream: torch.cuda.Stream):
        self.store = store
        self.buf = buf
        self.B = buf.numel()
        self.copy_stream = copy_stream
        self.items: list[tuple[int, int, int]] = []
        self.active = False
        self.copied_bytes = 0

    # ------------------------------------------------------------------ per chunk
    def begin(self, layers) -> None:
        """Schedule every non-resident expert of `layers` (in order) and issue the first copies."""
        st = self.store
        items, pos, index = [], [], {}
        v = 0
        for layer in layers:
            blob = st.arena[layer].blob
            size = -(-blob // ALIGN) * ALIGN
            if size > self.B:
                raise ValueError(f"expert stream ring of {self.B} B is smaller than one expert ({size} B)")
            for e in np.flatnonzero(st.slot[layer] < 0).tolist():
                if v // self.B != (v + size - 1) // self.B:  # never straddle the end of the ring
                    v = (v // self.B + 1) * self.B
                index[(layer, e)] = len(items)
                items.append((layer, e, blob))
                pos.append(v)
                v += size
        self.items, self.pos, self.index = items, pos, index
        self.size = [-(-b // ALIGN) * ALIGN for _, _, b in items]
        self.n = len(items)
        self.issued = 0  # items [0, issued) have their copies queued
        self.consumed = 0  # items [0, consumed) have been read (their consumption event recorded)
        self.copied_ev: list = [None] * self.n
        self.cons_ev: list = [None] * self.n
        self.waited = -1  # newest item whose consumption event the copy stream already waits on
        self.active = True
        # the previous chunk's last ranges may still read the ring
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        self.pump()

    def end(self) -> None:
        self.active = False
        self.items = []

    # ------------------------------------------------------------------ copies
    def _free_until(self, i: int) -> bool:
        """Can item i's copy be queued: every item it overwrites has been consumed."""
        if i == 0:
            return True
        oldest = self.pos[self.consumed] if self.consumed < self.n else self.pos[i]
        return self.pos[i] + self.size[i] - oldest <= self.B

    def pump(self, upto: int | None = None) -> None:
        """Queue copies while the ring has room. `upto`: the caller needs items [0, upto) queued (they always fit:
        everything before them has been consumed)."""
        if not self.active or self.issued >= self.n:
            return
        st = self.store
        pending = []
        with torch.cuda.stream(self.copy_stream):
            while self.issued < self.n and self._free_until(self.issued):
                i = self.issued
                # the newest item whose bytes this copy overwrites: its consumption must be complete first
                j = bisect.bisect_left(self.pos, self.pos[i] + self.size[i] - self.B) - 1
                if j > self.waited:
                    self.copy_stream.wait_event(self.cons_ev[j])
                    self.waited = j
                layer, e, blob = self.items[i]
                p = self.pos[i] % self.B
                self.buf[p:p + blob].copy_(st.arena[layer].data[e], non_blocking=True)
                self.copied_bytes += blob
                pending.append(i)
                self.issued += 1
                if len(pending) == EVENT_EVERY:
                    self._record_copied(pending)
                    pending = []
            if pending:
                self._record_copied(pending)
        if upto is not None and self.issued < upto:
            raise RuntimeError(f"expert stream: item {upto - 1} not queued ({self.issued} queued, "
                               f"{self.consumed} consumed, ring {self.B} B)")

    def _record_copied(self, idx: list[int]) -> None:
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        for i in idx:
            self.copied_ev[i] = ev

    # ------------------------------------------------------------------ the layer side
    def range_items(self, layer: int, e0: int, e1: int) -> tuple[int, int]:
        """Item index span [a, b) of the layer's non-resident experts in [e0, e1) (contiguous in the order)."""
        lo = hi = None
        for e in range(e0, e1):
            i = self.index.get((layer, e))
            if i is not None:
                lo = i if lo is None else lo
                hi = i + 1
        if lo is None:
            return self.consumed, self.consumed
        return lo, hi

    def acquire(self, a: int, b: int) -> None:
        """Make the main stream wait until items [a, b) have landed."""
        if b <= a:
            return
        self.pump(upto=b)
        torch.cuda.current_stream().wait_event(self.copied_ev[b - 1])

    def view(self, layer: int, e: int) -> torch.Tensor:
        i = self.index[(layer, e)]
        p = self.pos[i] % self.B
        return self.buf[p:p + self.items[i][2]]

    def release(self, b: int) -> None:
        """Items [consumed, b) were read by the work queued so far on the main stream; queue more copies."""
        if b <= self.consumed:
            return
        ev = torch.cuda.Event()
        ev.record()
        for i in range(self.consumed, b):
            self.cons_ev[i] = ev
        self.consumed = b
        self.pump()

# SPDX-License-Identifier: Apache-2.0
"""KV precision zones: INT8 shadow pages over an INT4 KV cache (policy oracle).

Intent (KV-PRECISION-SWITCHING.md, "Real kernel: design"):

* Every KV page stays INT4. A fixed pool of INT8 *shadow* pages holds a second,
  INT8 copy (rotated space) of the pages that cover a request's attention sinks
  (tokens ``< sink``) and its most recent ``recent`` tokens.
* The reader uses INT8 for token ``t`` of a sequence of length ``L`` iff the
  token's physical page has a shadow and ``t < sink or t >= L - recent``;
  everything else reads INT4. Leaving the window costs nothing (the INT4 copy
  always exists).
* A shadow is only ever attached to a page at the page's *fresh* write (slot 0
  written this step), so every slot written while attached has its INT8 copy.
  A page that is in the window but was written without a shadow (resumed prefix,
  shadow evicted) reads INT4: correct, just not INT8.
* Pages shared through the prefix cache keep their shadow: the content is the
  same, so a resumed conversation can still read its sinks as INT8.
* Any page written outside the INT4 write kernel (host-tier restore, connector
  load) must go through :meth:`ShadowPool.invalidate`. A copy-on-write copy
  (a prefix hit ending inside a page) goes through :meth:`ShadowPool.copy`: the
  destination gets its own shadow holding the source's INT8 copy, so a resumed
  turn keeps reading its newest page as INT8.
* Pool full: evict the shadow least recently wanted (never one wanted this step).

This module is the CPU reference: ``step`` returns the ``shadow_of`` changes the
GPU copy must apply before the step's KV write. ``reads_int8`` is the reader rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ZoneWrite:
    """One request's KV writes this step: tokens ``[start, start + n)``."""

    block_ids: list[int]
    start: int
    n: int


class ShadowPool:
    def __init__(self, num_blocks: int, num_shadows: int, block_size: int,
                 sink: int, recent: int):
        assert 0 <= sink <= block_size, "sinks must fit in the first page"
        self.bs = block_size
        self.sink = sink
        self.recent = recent
        self.shadow_of = np.full(num_blocks, -1, dtype=np.int32)
        self.owner = np.full(num_shadows, -1, dtype=np.int64)  # shadow -> block
        self.last_wanted = np.full(num_shadows, -1, dtype=np.int64)
        self.free = list(range(num_shadows - 1, -1, -1))
        self.t = 0
        self.stats = {"attached": 0, "evicted": 0, "no_room": 0, "copied": 0}

    def _wanted(self, bi: int, end: int) -> bool:
        return (bi == 0 and self.sink > 0) or (bi + 1) * self.bs > end - self.recent

    def _detach(self, blk: int, changes: dict[int, int]) -> int:
        s = int(self.shadow_of[blk])
        self.shadow_of[blk] = -1
        self.owner[s] = -1
        changes[blk] = -1
        return s

    def _take(self, changes: dict[int, int]) -> int:
        if self.free:
            return self.free.pop()
        cand = np.where((self.owner >= 0) & (self.last_wanted < self.t))[0]
        if len(cand) == 0:
            return -1
        s = int(cand[np.argmin(self.last_wanted[cand])])
        self._detach(int(self.owner[s]), changes)
        self.stats["evicted"] += 1
        return s

    def step(self, writes: list[ZoneWrite]) -> dict[int, int]:
        """Apply one step's writes; returns {block: new shadow_of value}."""
        self.t += 1
        changes: dict[int, int] = {}
        fresh: list[tuple[int, int]] = []
        for w in writes:
            end = w.start + w.n
            nb = -(-end // self.bs)
            for bi in range(nb):  # refresh want-times first so eviction spares them
                blk = w.block_ids[bi]
                s = self.shadow_of[blk]
                if s >= 0 and self._wanted(bi, end):
                    self.last_wanted[s] = self.t
            if w.n <= 0:
                continue
            for bi in range(w.start // self.bs, nb):
                if max(w.start, bi * self.bs) == bi * self.bs:  # slot 0 written: fresh
                    fresh.append((w.block_ids[bi], bi if self._wanted(bi, end) else -1))
        for blk, bi in fresh:
            if self.shadow_of[blk] >= 0:  # old content: drop before (maybe) reattaching
                self.free.append(self._detach(blk, changes))
            if bi < 0:
                continue
            s = self._take(changes)
            if s < 0:
                self.stats["no_room"] += 1
                continue
            self.shadow_of[blk] = s
            self.owner[s] = blk
            self.last_wanted[s] = self.t
            changes[blk] = s
            self.stats["attached"] += 1
        return changes

    def invalidate(self, blocks) -> dict[int, int]:
        """Pages whose content changed outside the INT4 write kernel (copy-on-write
        copies, host-tier restores, KV connector loads): their shadows are stale."""
        changes: dict[int, int] = {}
        for blk in blocks:
            if self.shadow_of[blk] >= 0:
                self.free.append(self._detach(int(blk), changes))
        return changes

    def copy(self, pairs) -> tuple[dict[int, int], list[tuple[int, int]]]:
        """Copy-on-write (src, dst) pages: dst drops any shadow it had and, when src
        has one, gets a fresh shadow to receive src's INT8 rows. Returns the
        ``shadow_of`` changes and the (src shadow, dst shadow) rows to copy."""
        changes: dict[int, int] = {}
        rows: list[tuple[int, int]] = []
        for src, dst in pairs:
            src, dst = int(src), int(dst)
            if self.shadow_of[dst] >= 0:
                self.free.append(self._detach(dst, changes))
            s_src = int(self.shadow_of[src])
            if s_src < 0:
                continue
            self.last_wanted[s_src] = self.t  # the take below must not evict it
            s = self._take(changes)
            if s < 0:
                self.stats["no_room"] += 1
                continue
            self.shadow_of[dst] = s
            self.owner[s] = dst
            self.last_wanted[s] = self.t
            changes[dst] = s
            rows.append((s_src, s))
            self.stats["copied"] += 1
        return changes, rows

    def reads_int8(self, block_ids: list[int], t: int, seq_len: int) -> bool:
        blk = block_ids[t // self.bs]
        return self.shadow_of[blk] >= 0 and (t < self.sink or t >= seq_len - self.recent)


class ZoneShadow:
    """One attention layer's INT8 shadow pages (GPU) + the shared ``shadow_of`` map.

    shk/shv: int8 [num_shadows, block_size, kv_heads, head_size] (rotated space,
    the same vector the INT4 page quantizes); shks/shvs: fp32 [num_shadows,
    block_size, kv_heads]. ``shadow_of``: int32 [num_blocks], shared by every
    layer of the KV group (block ids are shared), updated once per step from
    :meth:`ShadowPool.step` before the KV writes.
    """

    def __init__(self, shadow_of, num_shadows: int, block_size: int, kv_heads: int,
                 head_size: int, sink: int, recent: int, device):
        import torch

        self.shadow_of = shadow_of
        shape = (num_shadows, block_size, kv_heads, head_size)
        self.shk = torch.zeros(shape, dtype=torch.int8, device=device)
        self.shv = torch.zeros(shape, dtype=torch.int8, device=device)
        self.shks = torch.zeros(shape[:3], dtype=torch.float32, device=device)
        self.shvs = torch.zeros(shape[:3], dtype=torch.float32, device=device)
        self.sink = sink
        self.recent = recent

    def kernel_args(self) -> dict:
        return dict(
            shadow_of_ptr=self.shadow_of, shk_ptr=self.shk, shv_ptr=self.shv,
            shks_ptr=self.shks, shvs_ptr=self.shvs,
            stride_sh_blk=self.shk.stride(0), stride_sh_slot=self.shk.stride(1),
            stride_sh_head=self.shk.stride(2),
            stride_shs_blk=self.shks.stride(0), stride_shs_slot=self.shks.stride(1),
            ZONES=True,
        )

    def read_args(self) -> dict:
        args = self.kernel_args()
        args.update(zone_sink=self.sink, zone_recent=self.recent)
        return args


class ZoneDriver:
    """Per-step glue between the V2 runner and the INT4 attention layers.

    The runner reports block ids as the scheduler assigns them (manager blocks;
    each maps to ``r`` kernel blocks), the steps' writes, finished requests and
    pages written outside the INT4 kernel. The driver runs :class:`ShadowPool` in
    kernel-block units and applies its changes to the GPU ``shadow_of`` map before
    the step's KV writes (in place: CUDA graphs keep their pointers).
    """

    def __init__(self, impls: list, kv_caches: list, manager_block_size: int,
                 max_num_seqs: int, device, sink: int, recent: int, pages: int = 0):
        import math

        import torch

        key_cache, _ = impls[0]._pth_key_value_caches(kv_caches[0])
        nkb, kbs, heads, half = (int(x) for x in key_cache.shape)
        assert manager_block_size % kbs == 0, (manager_block_size, kbs)
        self.r = manager_block_size // kbs
        self.kbs = kbs
        sink = min(sink, kbs)
        if pages <= 0:
            pages = max_num_seqs * (math.ceil(recent / kbs) + 2)
        self.shadow_of = torch.full((nkb,), -1, dtype=torch.int32, device=device)
        self.pool = ShadowPool(nkb, pages, kbs, sink, recent)
        self.layers = []
        for impl in impls:
            zs = ZoneShadow(self.shadow_of, pages, kbs, heads, 2 * half, sink, recent, device)
            impl._kv_zones = zs
            self.layers.append(zs)
        self.req_blocks: dict[str, list[int]] = {}
        self.bytes = len(impls) * pages * kbs * heads * (2 * 2 * half + 2 * 4)
        self.desc = (f"KV zones: {len(impls)} INT4 layers, sink {sink} + recent {recent} tokens INT8, "
                     f"{pages} shadow pages of {kbs} tokens ({self.bytes / 2**20:.0f} MiB), "
                     f"{nkb} kernel blocks (x{self.r} per manager block)")

    def _kernel(self, mgr_ids) -> list[int]:
        r = self.r
        return [b * r + j for b in mgr_ids for j in range(r)]

    def on_blocks(self, req_id: str, mgr_ids, overwrite: bool) -> None:
        kb = self._kernel(mgr_ids)
        if overwrite or req_id not in self.req_blocks:
            self.req_blocks[req_id] = kb
        else:
            self.req_blocks[req_id].extend(kb)

    def drop(self, req_id: str) -> None:
        self.req_blocks.pop(req_id, None)

    def invalidate(self, mgr_ids) -> None:
        self._apply(self.pool.invalidate(self._kernel(mgr_ids)))

    def copy(self, mgr_pairs) -> None:
        """Copy-on-write (src, dst) manager pages: carry src's INT8 shadow to dst."""
        if not mgr_pairs:
            return
        import torch

        r = self.r
        pairs = [(s * r + j, d * r + j) for s, d in mgr_pairs for j in range(r)]
        changes, rows = self.pool.copy(pairs)
        self._apply(changes)
        if not rows:
            return
        dev = self.shadow_of.device
        src = torch.tensor([a for a, _ in rows], dtype=torch.int64).to(dev, non_blocking=True)
        dst = torch.tensor([b for _, b in rows], dtype=torch.int64).to(dev, non_blocking=True)
        for zs in self.layers:
            for t in (zs.shk, zs.shv, zs.shks, zs.shvs):
                t.index_copy_(0, dst, t.index_select(0, src))

    def step(self, items) -> None:
        """items: (req_id, num_computed_tokens, num_scheduled_tokens) per scheduled request."""
        writes = [ZoneWrite(self.req_blocks[rid], start, n) for rid, start, n in items
                  if rid in self.req_blocks and n > 0]
        if writes:
            self._apply(self.pool.step(writes))

    def _apply(self, changes: dict[int, int]) -> None:
        if not changes:
            return
        import torch

        idx = torch.tensor(list(changes.keys()), dtype=torch.int64)
        val = torch.tensor(list(changes.values()), dtype=torch.int32)
        dev = self.shadow_of.device
        self.shadow_of.index_copy_(0, idx.to(dev, non_blocking=True), val.to(dev, non_blocking=True))


def make_zone_driver(static_forward_context: dict, kv_cache_config, max_num_seqs: int, device):
    """VLLM_KV_ZONES=1: build the driver over every INT4 per-token-head layer, else None.
    Knobs: VLLM_KV_ZONES_SINK (64), VLLM_KV_ZONES_RECENT (16384), VLLM_KV_ZONES_SEATS (max_num_seqs:
    requests that get a full INT8 window), VLLM_KV_ZONES_PAGES (0 = auto: seats x (recent / page + 2))."""
    import os

    import torch

    if os.environ.get("VLLM_KV_ZONES", "0") != "1":
        return None
    from vllm.v1.kv_cache_interface import KVQuantMode

    impls, caches, names = [], [], []
    for name, layer in static_forward_context.items():
        impl = getattr(layer, "impl", None)
        kv = getattr(layer, "kv_cache", None)
        if (impl is None or getattr(impl, "_kv_quant_mode", None) != KVQuantMode.INT4_PER_TOKEN_HEAD
                or not isinstance(kv, torch.Tensor) or kv.numel() == 0):
            continue
        impls.append(impl)
        caches.append(kv)
        names.append(name)
    if not impls:
        return None
    groups = [g for g in kv_cache_config.kv_cache_groups if names[0] in g.layer_names]
    assert groups and all(n in groups[0].layer_names for n in names), "INT4 layers span KV groups"
    gid = kv_cache_config.kv_cache_groups.index(groups[0])
    seats = int(os.environ.get("VLLM_KV_ZONES_SEATS", "0")) or max_num_seqs
    drv = ZoneDriver(impls, caches, int(groups[0].block_size), seats, device,
                     int(os.environ.get("VLLM_KV_ZONES_SINK", "64")),
                     int(os.environ.get("VLLM_KV_ZONES_RECENT", "16384")),
                     int(os.environ.get("VLLM_KV_ZONES_PAGES", "0")))
    drv.group = gid
    return drv

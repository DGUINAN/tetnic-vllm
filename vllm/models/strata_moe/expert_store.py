# SPDX-License-Identifier: Apache-2.0
"""TieredExpertStore: the routed experts of any GGUF mixture-of-experts model kept in tiers (STRATA-INTEGRATION 7).

  * every expert in a pinned host arena per layer (gate | up | down blob layout, NUMA-interleaved pages: the CPU pool's
    threads span every node);
  * a VRAM slot pool (slots of the largest blob, any layer's expert fits any slot) holding the residents;
  * a residency policy: the static start ranking (e.g. Strata's expert profile) and, if enabled, Strata's heat
    policy (every pick +1 heat, decay every few windows, up to `swaps` hot misses replace the coldest residents per
    window: one PCIe copy each on a side stream, published once copied);
  * the dispatch: per layer and window, the resident experts on the GPU (native_expert_grouped) and the rest on the CPU
    pool meanwhile (moe_dispatch: one call), into two parts buffers the combine adds.

Model code calls, per MoE layer of a window of T tokens: `prepare(x, T)` inside its (graph-captured) segment after the
router, `dispatch(layer, ids, T)` on the host between segments, `parts(T)` inside the next segment for the combine;
`end_window()` once per window. Nothing here knows the model: the arenas come from the caller.

With VLLM_STRATA_DEVPLAN=1 (tetnic, for cards where most experts are resident, e.g. a V100) `dispatch_dev(layer, ids,
T)` replaces `dispatch` and runs inside the segment: the plan is built on the device from a VRAM copy of the slot
table, the missing experts are gathered from the pinned arena into staging slots, and one native_expert_grouped call
serves the whole layer - no host round trip, so a window replays as graphs end to end.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import struct
import warnings
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch

# The arena's pages spread over every NUMA node (MPOL_INTERLEAVE while it is allocated). On the 2-socket xeon-ai-2
# a layer's 7 CPU experts take 0.28 ms interleaved vs 0.40 ms on the loader's node; the pinned arena alone went from
# 28 to 13 ms of CPU pool per token. 0 = the default policy.
NUMA_INTERLEAVE = os.environ.get("VLLM_STRATA_NUMA_INTERLEAVE", "1") == "1"
# The heat policy (Strata's). Replay of Flash-Next's parity prompts at 4878 slots (tools/strata/cache_sim.py):
# 24 swaps -> decode hit rate 61-83% (static profile 21-46%). VLLM_STRATA_CACHE_SWAPS=0 keeps the start placement.
CACHE_SWAPS = int(os.environ.get("VLLM_STRATA_CACHE_SWAPS", "24"))
CACHE_DECAY = float(os.environ.get("VLLM_STRATA_CACHE_DECAY", "0.7"))
CACHE_DECAY_EVERY = int(os.environ.get("VLLM_STRATA_CACHE_DECAY_EVERY", "4"))
PROF = os.environ.get("VLLM_STRATA_RUNNER_PROF") == "1"
# The VRAM slot pool is allocated in segments of this many slots, so a prompt can borrow whole segments for its chunk
# buffers (lend / restore) and hand them back refilled with the hottest experts.
SEGMENT = int(os.environ.get("VLLM_STRATA_CACHE_SEGMENT", "256"))
# tetnic all-GPU dispatch (see the module docstring). TAIL_SKIP: Strata's route tail skip on the device plan - a missing
# expert that every row of the window routes at rank >= TAIL_SKIP is dropped (0 = off; Strata's default is 7).
DEVPLAN = os.environ.get("VLLM_STRATA_DEVPLAN") == "1"
TAIL_SKIP = int(os.environ.get("VLLM_STRATA_TAIL_SKIP", "0"))
SIZE_CLASSES = os.environ.get("VLLM_STRATA_SIZE_CLASSES", "1") == "1"
# tetnic: one CPU pool per NUMA node (2-node hosts), each reading its own node's copy of the arena (2x the host RAM of
# the experts): the CPU half of the routed experts is memory-bound, and one socket's local reads matched both sockets
# reading the interleaved arena (UD-Q4_K_XL, V100 host). Off by default.
NUMA_POOLS = os.environ.get("VLLM_STRATA_NUMA_POOLS") == "1"
# tetnic: the CPU expert pool's workers pinned to these logical processors (a cpulist, e.g. "1-8,18-26": one cluster per
# socket, as Strata's --pool-cores on xeon-ai-2); unset = one worker per physical core.
POOL_CORES = os.environ.get("VLLM_STRATA_POOL_CORES", "")


def parse_cpulist(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if part.strip():
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
    return out
# tetnic: the host dispatch's per-layer loop in C++ (tetnic_window_loop) when the segments are captured graphs; it
# removes the Python loop (~30 ms of a ~90 ms UD-Q4_K_XL verify window on a V100). 0 = the Python loop.
CXX_LOOP = os.environ.get("VLLM_STRATA_CXX_LOOP", "1") == "1"
# tetnic 2026-12-13: with the device plan and EVERY expert resident (Qwen4-35B-A3B on a 32 GB V100), skip the per-window
# routing read-back and heat policy (a sync + numpy per layer, CPU time with the GPU idle). 0 = always run them.
RESIDENT_FAST = os.environ.get("VLLM_STRATA_RESIDENT_FAST", "0") == "1"
ALLRES_SKIP = os.environ.get("VLLM_STRATA_ALLRES_SKIP", "1") == "1"   # tetnic 2026-12-13, see dispatch_dev
# tetnic: log the cache's hit rate (distinct experts per layer and window resident, Strata's measure) every N windows;
# 0 = off.
HIT_LOG = int(os.environ.get("VLLM_STRATA_HIT_LOG", "1024"))
# tetnic: the cache's swap-in copies issued a slice per layer inside the next C++ window loop (tetnic_swap_queue) instead
# of all at once after the window, where they delayed the loop's per-layer transfers; 0 = at once, 1 = while the CPU
# computes the layer's misses, 2 = while the GPU computes the layer (after its graph launch). Unset: what measured best
# per card (30 Oct, HumanEval decode, two runs each): 2 on the RTX 3060 (48.7/48.0 vs 47.8 at 1), 0 on the V100 (53.0/52.2
# vs 52.8/51.9 at 2, 51.1/49.3 at 1; story probe 31.7/30.9 vs 28.9/28.8 at 2), so 0 below sm_80 and 2 from sm_80 on.
SWAP_DEFER = os.environ.get("VLLM_STRATA_SWAP_DEFER")


def _swap_defer() -> int:
    if SWAP_DEFER is not None:
        return int(SWAP_DEFER)
    return 0 if torch.cuda.get_device_capability()[0] < 8 else 2


# tetnic: the cache's admission rule. "heat": every window, the hottest misses (up to CACHE_SWAPS) replace the coldest
# residents of their size class anywhere, when hotter. "strata" (Strata's adapt(), from its intent): every CACHE_EVERY
# windows, per layer, the non-resident experts used at least CACHE_MIN_USE times replace that layer's coldest residents
# while the gain is at least CACHE_MIN_GAIN; the best swaps by gain (up to CACHE_SWAPS) go; the heat decays by
# CACHE_DECAY after each round. Layers keep their share of the slots.
CACHE_RULE = os.environ.get("VLLM_STRATA_CACHE_RULE", "heat")
CACHE_EVERY = int(os.environ.get("VLLM_STRATA_CACHE_EVERY", "4"))
CACHE_MIN_GAIN = float(os.environ.get("VLLM_STRATA_CACHE_MIN_GAIN", "1.5"))
CACHE_MIN_USE = float(os.environ.get("VLLM_STRATA_CACHE_MIN_USE", "2"))


class ExpertArenaLike(Protocol):
    """One layer's routed experts: data [n_expert, blob] uint8 (pinned host), gate/up and down GGUF types."""
    gu_type: int
    d_type: int
    blob: int
    data: torch.Tensor


@contextlib.contextmanager
def numa_interleave(enabled: bool = True):
    """This thread's allocations interleave over all memory nodes (set_mempolicy MPOL_INTERLEAVE), then back to the
    default policy. A no-op off Linux/x86-64 or with one node."""
    nodes = sorted(int(d.name[4:]) for d in Path("/sys/devices/system/node").glob("node[0-9]*")) \
        if Path("/sys/devices/system/node").is_dir() else []
    libc = ctypes.CDLL(None, use_errno=True) if enabled and len(nodes) > 1 and os.uname().machine == "x86_64" else None
    if libc is not None:
        mask = ctypes.c_ulong(sum(1 << n for n in nodes))
        if libc.syscall(238, 3, ctypes.byref(mask), max(nodes) + 2) != 0:  # SYS_set_mempolicy, MPOL_INTERLEAVE
            libc = None
    try:
        yield
    finally:
        if libc is not None:
            libc.syscall(238, 0, None, 0)  # MPOL_DEFAULT


def read_strata_profile(path: str) -> list[tuple[int, int]]:
    """Strata's expert-cache profile: every (layer, expert) pair, hottest first ("STRP", ver, layers, experts, slots, n)."""
    blob = Path(path).read_bytes()
    if blob[:4] != b"STRP":
        raise ValueError(f"{path}: not a Strata expert profile")
    n = struct.unpack_from("<5I", blob, 4)[4]
    return [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]


def strata_profile_for(path: str, n_layer: int, n_expert: int) -> list[tuple[int, int]] | None:
    """The profile's ranking when it was made for this model's shape (its header's layers/experts), else None.
    A profile from another model (e.g. Flash-Next's default path under Qwen4-35B-A3B) would index experts that do
    not exist; None falls back to the layer-major start order, which the heat policy then adapts."""
    try:
        blob = Path(path).read_bytes()
    except OSError:
        return None
    if blob[:4] != b"STRP":
        raise ValueError(f"{path}: not a Strata expert profile")
    _ver, layers, experts, _slots, _n = struct.unpack_from("<5I", blob, 4)
    if experts != n_expert or layers > n_layer:
        warnings.warn(f"{path}: expert profile is for {layers} layers x {experts} experts, this model has "
                      f"{n_layer} x {n_expert}; ignoring it (layer-major start order)")
        return None
    return read_strata_profile(path)


def numa_nodes() -> list[int]:
    d = Path("/sys/devices/system/node")
    return sorted(int(n.name[4:]) for n in d.glob("node[0-9]*")) if d.is_dir() else []


@contextlib.contextmanager
def numa_bind(node: int):
    """This thread's allocations on one memory node (set_mempolicy MPOL_BIND), then back to the default policy."""
    libc = ctypes.CDLL(None, use_errno=True) if os.uname().machine == "x86_64" else None
    if libc is not None:
        mask = ctypes.c_ulong(1 << node)
        if libc.syscall(238, 2, ctypes.byref(mask), node + 2) != 0:  # SYS_set_mempolicy, MPOL_BIND
            libc = None
    try:
        yield
    finally:
        if libc is not None:
            libc.syscall(238, 0, None, 0)


def node_cores(node: int, skip: tuple[int, ...] = ()) -> list[int]:
    """One logical processor per physical core of a node (the first SMT sibling), minus `skip`."""
    cpus = []
    for part in Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip().split(","):
        a, _, b = part.partition("-")
        cpus += list(range(int(a), int(b or a) + 1))
    first = []
    for c in cpus:
        sib = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
        if int(sib.replace("-", ",").split(",")[0]) == c and c not in skip:
            first.append(c)
    return first


def load_arenas(make: Callable[[int], ExpertArenaLike], n_layer: int, numa: bool = NUMA_INTERLEAVE):
    """Every layer's arena, allocated under the interleave policy (NUMA_POOLS: on node 0; node 1 gets a copy)."""
    if NUMA_POOLS and len(numa_nodes()) == 2:
        with numa_bind(0):
            return [make(layer) for layer in range(n_layer)]
    with numa_interleave(numa):
        return [make(layer) for layer in range(n_layer)]


@dataclass
class HeatPolicy:
    swaps: int = CACHE_SWAPS
    decay: float = CACHE_DECAY
    decay_every: int = CACHE_DECAY_EVERY


class TieredExpertStore:
    def __init__(self, ops, arenas: list[ExpertArenaLike], n_embd: int, n_ff: int, n_expert: int, k: int,
                 max_tok: int, device: str = "cuda", vram_slots: int | None = None, vram_headroom_mib: int = 768,
                 start_ranking: list[tuple[int, int]] | None = None, policy: HeatPolicy | None = None,
                 pool_workers: int = 0):
        """vram_slots: resident experts (None = as many as fit leaving vram_headroom_mib free; 0 = all on the CPU).
        start_ranking: (layer, expert) pairs hottest first (default: layer-major order). policy: None = HeatPolicy()
        with the knobs; swaps = 0 keeps the start placement."""
        self.ops, self.arena, self.dev = ops, arenas, device
        self.n_layer, self.n_embd, self.n_ff, self.n_expert, self.k, self.MT = (len(arenas), n_embd, n_ff, n_expert,
                                                                                 k, max_tok)
        self.policy = policy or HeatPolicy()
        self.pool2, self.arena2 = 0, []
        if NUMA_POOLS and len(numa_nodes()) == 2:
            self.pool = ops.cpu_pool_create_on(node_cores(0, skip=(0,)), True)
            self.pool2 = ops.cpu_pool_create_on(node_cores(1), False)
            with numa_bind(1):
                for a in arenas:
                    t = torch.empty_like(a.data, pin_memory=True)
                    t.copy_(a.data)
                    self.arena2.append(t.view(-1))
        elif POOL_CORES:
            self.pool = ops.cpu_pool_create_on(parse_cpulist(POOL_CORES), True)
        else:
            self.pool = ops.cpu_pool_create(pool_workers, pool_workers <= 0, True)
        for layer, a in enumerate(arenas):
            if not ops.native_expert_supported(a.gu_type, a.d_type, n_embd, n_ff):
                raise RuntimeError(f"layer {layer}: no GPU expert kernels for types {a.gu_type}/{a.d_type}")
        self.max_blob = max(a.blob for a in arenas)
        # tetnic: slots come in one size per distinct blob size (a layer's experts only use slots of its size), so a
        # mixed-quant model does not pay the largest layer's blob for every slot (IQ3_S: 23% of the cache,
        # UD-Q4_K_XL: 22%). VLLM_STRATA_SIZE_CLASSES=0: one class of the largest blob, as before.
        sizes = sorted({a.blob for a in arenas}) if SIZE_CLASSES else [self.max_blob]
        self.cls_size = sizes
        self.layer_cls = np.array([sizes.index(a.blob) if SIZE_CLASSES else 0 for a in arenas], dtype=np.int64)
        ranking = start_ranking or [(lay, e) for lay in range(self.n_layer) for e in range(n_expert)]
        ranking_l = [(lay, e) for lay, e in ranking if lay < self.n_layer]
        if vram_slots is None:
            free, _ = torch.cuda.mem_get_info()
            budget, ranked = max(0, free - vram_headroom_mib * 2**20), []
            for lay, e in ranking_l:
                b = sizes[self.layer_cls[lay]]
                if b > budget:
                    break
                budget -= b
                ranked.append((lay, e))
        else:
            ranked = ranking_l[:vram_slots]
        cap = int(os.environ.get("VLLM_STRATA_EXPERT_SLOTS_MAX", "0"))  # A/B: same GPU/CPU expert split in both arms
        if cap > 0:
            ranked = ranked[:cap]
        ranked.sort(key=lambda le: self.layer_cls[le[0]])  # slots grouped by class (stable: rank order within)
        self.n_slots = n_slots = len(ranked)
        # the full ranking (every pair), the order restore() falls back to where the heat does not decide
        self.rank = np.full(self.n_layer * n_expert, len(ranking), dtype=np.int64)
        for i, (lay, e) in enumerate(ranking):
            if lay < self.n_layer:
                self.rank[lay * n_expert + e] = min(self.rank[lay * n_expert + e], i)
        counts = np.bincount([self.layer_cls[lay] for lay, _ in ranked], minlength=len(sizes)) if ranked else \
            np.zeros(len(sizes), dtype=np.int64)
        self.slot_cls = np.repeat(np.arange(len(sizes)), counts).astype(np.int64)
        self.slot_seg = np.zeros(max(n_slots, 1), dtype=np.int64)
        self.slot_pos = np.zeros(max(n_slots, 1), dtype=np.int64)
        self.segs: list[torch.Tensor | None] = []
        self.seg_cls: list[int] = []
        self.seg_n: list[int] = []
        i = 0
        for c, n_c in enumerate(counts.tolist()):
            for s0 in range(0, n_c, SEGMENT):
                n = min(SEGMENT, n_c - s0)
                self.slot_seg[i:i + n] = len(self.segs)
                self.slot_pos[i:i + n] = np.arange(n)
                self.segs.append(torch.empty(n, sizes[c], dtype=torch.uint8, device=device))
                self.seg_cls.append(c)
                self.seg_n.append(n)
                i += n
        self.lent = 0  # segments lent out, from the end
        self.slot = np.full((self.n_layer, n_expert), -1, dtype=np.int64)  # device address of a resident, or -1
        self.slot_t = torch.from_numpy(self.slot)  # shares memory: moe_dispatch reads the live rows
        self.slot_index = np.full((self.n_layer, n_expert), -1, dtype=np.int64)  # its slot, or -1
        self.slot_owner = np.full(max(n_slots, 1), -1, dtype=np.int64)  # pair id layer * n_expert + e, -1 = free
        for i, (lay, e) in enumerate(ranked):
            a = arenas[lay]
            self.row(i)[:a.blob].copy_(a.data[e], non_blocking=True)
            self.slot_owner[i] = lay * n_expert + e
            self._publish(i, lay * n_expert + e)
        torch.cuda.synchronize()
        cache_bytes = sum(int(n) * sizes[c] for c, n in enumerate(counts.tolist()))
        print(f"[strata store] {n_slots} expert slots ({n_slots / max(1, self.n_layer * n_expert):.1%} of all), "
              f"{cache_bytes / 2**30:.2f} GiB of VRAM in {len(sizes)} size class(es); headroom {vram_headroom_mib} MiB",
              flush=True)
        self.heat = np.zeros(self.n_layer * n_expert)
        self.step_ids: list[np.ndarray] = [np.empty(0, np.int64)] * self.n_layer
        self.copy_stream = torch.cuda.Stream()
        self.swap_defer = _swap_defer()
        self.pending: list[tuple[torch.cuda.Event, np.ndarray, np.ndarray]] = []  # copies in flight: slots, pairs
        self.n_windows = 0
        self.swaps_done = 0
        self.hits = [0, 0]  # routed picks served from VRAM, total
        self.dist_hits = [0, 0]  # C++ loop: distinct experts per layer and window resident, looked up
        self._hit_mark = [0, 0]
        self.trace: list[np.ndarray] | None = None  # set to [] to record every layer's routed ids (cache studies)
        self.prof = {"sync": 0.0, "dispatch": 0.0}
        # per-window buffers: R = routing rows of a full window
        R = max_tok * k
        f = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        pin = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, pin_memory=True, device="cpu")  # noqa: E731
        self.x_q8 = torch.empty(ops.q8_1_bytes(n_embd, max_tok), dtype=torch.uint8, device=device)
        self.parts_gpu, self.parts_cpu = f(R, n_embd), f(R, n_embd)
        self.scratch = torch.empty(ops.native_expert_scratch_bytes(R, n_ff), dtype=torch.uint8, device=device)
        # the GPU groups' plan: [grp_start (R + 1) | n_groups (1) | ent_dst (R) | ent_tok (R)], staged in pinned memory
        self.ex_ptr = torch.zeros(R, dtype=torch.int64, device=device)
        self.ex_meta = torch.zeros(3 * R + 2, dtype=torch.int32, device=device)
        self.ids_host, self.x_host, self.parts_host = pin(R, dt=torch.int32), pin(max_tok, n_embd), pin(R, n_embd)
        self.ids_np = self.ids_host.numpy()
        self.ptr_host, self.meta_host = pin(R, dt=torch.int64), pin(3 * R + 2, dt=torch.int32)
        self.devplan = DEVPLAN
        if self.devplan:
            if R > 128:
                raise RuntimeError(f"VLLM_STRATA_DEVPLAN: a window routes {R} rows; the device plan takes <= 128")
            i64 = lambda *s: torch.zeros(*s, dtype=torch.int64, device=device)  # noqa: E731
            i32 = lambda *s: torch.zeros(*s, dtype=torch.int32, device=device)  # noqa: E731
            self.slot_dev = i64(self.n_layer, n_expert)
            self.stage = torch.empty(R, self.max_blob, dtype=torch.uint8, device=device)
            self.dp_ptr, self.dp_start, self.dp_dst, self.dp_tok = i64(R), i32(R + 1), i32(R), i32(R)
            self.dp_src, self.dp_gdst = i64(R), i64(R)
            self.dp_counts = i32(self.n_layer, 4)  # per layer: groups, entries, gathered, dropped (last window)
            self.ids_dev = i32(self.n_layer, R)  # the window's routing, read back once per window for the heat
            self.dev_stats = np.zeros(4, dtype=np.int64)
            self.dev_R = 0
            self._slots_dirty = True
            self.sync_slots()

    def row(self, i: int) -> torch.Tensor:
        """Slot i's bytes (a [class size] uint8 device row)."""
        return self.segs[self.slot_seg[i]][self.slot_pos[i]]

    def resident_row(self, layer: int, e: int) -> torch.Tensor:
        return self.row(int(self.slot_index[layer, e]))

    def _publish(self, i: int, pair: int):
        E = self.n_expert
        self.slot[pair // E, pair % E] = self.row(i).data_ptr()
        self.slot_index[pair // E, pair % E] = i
        self._slots_dirty = True

    def _unpublish(self, pair: int):
        E = self.n_expert
        self.slot[pair // E, pair % E] = -1
        self.slot_index[pair // E, pair % E] = -1
        self._slots_dirty = True

    def sync_slots(self):
        """The device plan's copy of the slot table, on the compute stream: windows queued after this read it."""
        if getattr(self, "devplan", False) and self._slots_dirty:
            self.slot_dev.copy_(self.slot_t)
            self._slots_dirty = False

    def segment_bytes(self) -> int:
        """Bytes one lent segment frees, at least (the smallest segment: callers size their loan conservatively)."""
        live = [self.seg_n[s] * self.cls_size[self.seg_cls[s]] for s in range(len(self.segs)) if self.segs[s] is not None]
        return min(live) if live else SEGMENT * self.max_blob

    def lend(self, n_seg: int) -> int:
        """Free the last n_seg segments (their experts leave the cache) for the caller's buffers: the memory goes back
        to PyTorch's caching allocator. Returns the bytes freed. restore() takes them back."""
        self._swap_close()  # deferred swap copies issued first: the sync below must cover them
        torch.cuda.synchronize()  # every copy into a slot has landed
        self.end_window_publish()
        n_seg = min(n_seg, len(self.segs) - self.lent)
        freed = 0
        for s in range(len(self.segs) - self.lent - n_seg, len(self.segs) - self.lent):
            for i in np.flatnonzero(self.slot_seg[:self.n_slots] == s).tolist():
                if self.slot_owner[i] >= 0:
                    self._unpublish(int(self.slot_owner[i]))
                    self.slot_owner[i] = -1
            freed += self.seg_n[s] * self.cls_size[self.seg_cls[s]]
            self.segs[s] = None
        self.lent += n_seg
        self.sync_slots()
        return freed

    def restore(self):
        """Reallocate the lent segments and fill them with the hottest experts not resident (heat, then the start
        ranking)."""
        if not self.lent:
            return
        free_slots, end = [], len(self.segs)
        for s in range(len(self.segs) - self.lent, len(self.segs)):
            n, size = self.seg_n[s], self.cls_size[self.seg_cls[s]]
            try:
                seg = torch.empty(n, size, dtype=torch.uint8, device=self.dev)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()  # the borrower's freed blocks may sit cached and split: hand them back first
                try:
                    seg = torch.empty(n, size, dtype=torch.uint8, device=self.dev)
                except torch.OutOfMemoryError:
                    # something kept part of the lent memory: serve with fewer slots rather than fail the request
                    print(f"[strata store] restore: {len(self.segs) - s} of {self.lent} segments stay lent (no VRAM); "
                          f"{int((self.slot_seg[:self.n_slots] < s).sum())} slots in use", flush=True)
                    end = s
                    break
            self.segs[s] = seg
            free_slots += np.flatnonzero(self.slot_seg[:self.n_slots] == s).tolist()
        self.lent = len(self.segs) - end  # the lent segments are always the last ones
        out = np.flatnonzero(self.slot.reshape(-1) < 0)
        out = out[np.lexsort((self.rank[out], -self.heat[out]))]
        E = self.n_expert
        free_slots = np.array(free_slots, dtype=np.int64)
        for c in range(len(self.cls_size)):  # a class's free slots take its hottest non-resident experts
            fs = free_slots[self.slot_cls[free_slots] == c] if free_slots.size else free_slots
            pairs = out[self.layer_cls[out // E] == c][:fs.size]
            for i, pair in zip(fs.tolist(), pairs.tolist()):
                a = self.arena[pair // E]
                self.row(i)[:a.blob].copy_(a.data[pair % E], non_blocking=True)
                self.slot_owner[i] = pair
                self._publish(i, pair)
        torch.cuda.synchronize()
        self.sync_slots()

    def _swap_close(self):
        """The queued swap copies all issued (by the window loop, or here), then their completion event pending."""
        if getattr(self, "_swap_open", None) is None:
            return
        self.ops.tetnic_swap_flush()
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        self.pending.append((ev, *self._swap_open))
        self._swap_open = None

    def end_window_publish(self):
        """Publish the admissions whose copies have finished."""
        self._swap_close()
        keep = []
        for ev, slots_i, pairs in self.pending:
            if ev.query():
                for i, pr in zip(slots_i.tolist(), pairs.tolist()):
                    # a slot lent out (its segment freed) or reassigned since its copy was queued stays unpublished
                    if self.segs[self.slot_seg[i]] is not None and self.slot_owner[i] == pr:
                        self._publish(i, pr)
            else:
                keep.append((ev, slots_i, pairs))
        self.pending = keep

    def close(self):
        if getattr(self, "pool", None):
            self.ops.cpu_pool_destroy(self.pool)
            self.pool = None
        if getattr(self, "pool2", 0):
            self.ops.cpu_pool_destroy(self.pool2)
            self.pool2 = 0

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    # ---------------------------------------------------------------- per layer
    def prepare(self, x: torch.Tensor, T: int):
        """Inside the layer's segment, after the router: x's Q8_1 copy for the GPU experts; the GPU parts zeroed (rows
        the CPU serves must stay zero there). Graph-capturable."""
        if self.n_slots:
            self.ops.quantize_q8_1(x, self.x_q8, self.n_embd, T)
        self.parts_gpu[:T * self.k].zero_()

    def dispatch(self, layer: int, ids: torch.Tensor, x: torch.Tensor, T: int) -> int:
        """On the host between segments: ids [T * k] int32 (device), x [T, n_embd] (device) -> the parts buffers.
        Syncs the stream (the CPU needs the routing). Returns the resident (GPU) rows."""
        ops, k, R = self.ops, self.k, T * self.k
        if PROF:
            t = time.perf_counter()
        self.ids_host[:R].copy_(ids[:R], non_blocking=True)
        self.x_host[:T].copy_(x[:T], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        if PROF:
            self.prof["sync"] += time.perf_counter() - t
            t = time.perf_counter()
        sel = self.ids_np[:R].astype(np.int64)
        self.step_ids[layer] = sel
        u = np.unique(sel)
        self.dist_hits[0] += int((self.slot[layer, u] >= 0).sum())
        self.dist_hits[1] += int(u.size)
        if self.trace is not None:
            self.trace.append(sel.astype(np.int16))
        a = self.arena[layer]
        hits = ops.moe_dispatch(self.pool, a.gu_type, a.d_type, self.n_embd, self.n_ff, self.ids_host,
                                self.slot_t[layer], a.data.view(-1), a.blob, self.x_host[:T], self.parts_host, T, k,
                                self.ptr_host, self.meta_host, self.ex_ptr, self.ex_meta, self.x_q8, self.scratch,
                                self.parts_gpu, self.MT * k)
        if PROF:
            self.prof["dispatch"] += time.perf_counter() - t
        self.hits[0] += hits
        self.hits[1] += R
        if hits < R:
            self.parts_cpu[:R].copy_(self.parts_host[:R], non_blocking=True)
        else:
            self.parts_cpu[:R].zero_()
        return hits

    def dispatch_dev(self, layer: int, ids: torch.Tensor, T: int):
        """Inside the layer's segment, after prepare(): the routed parts for ids [T * k] (device) with no host work
        (graph-capturable). Resident experts compute from their slots, the rest from staging slots gathered from the
        pinned arena; TAIL_SKIP drops cold misses."""
        ops, k, R, a = self.ops, self.k, T * self.k, self.arena[layer]
        # tetnic 2026-12-13: every expert resident -> no heat read-back (end_window skips it), nothing staged, and
        # parts_cpu stays zero: the routing copy, the gather, the zeroing (and the add in parts()) are skipped
        allres = self._all_resident()
        if not allres:
            self.ids_dev[layer, :R].copy_(ids[:R])
        c = self.dp_counts[layer]
        ops.tetnic_moe_devplan(ids, R, k, self.slot_dev[layer], a.data.view(-1), a.blob, self.stage, R, TAIL_SKIP,
                               self.dp_ptr, self.dp_start, c, self.dp_dst, self.dp_tok, self.dp_src, self.dp_gdst)
        if not allres:
            ops.tetnic_expert_gather(self.dp_src, self.dp_gdst, c, a.blob, R)
        ops.native_expert_grouped(a.gu_type, a.d_type, self.n_embd, self.n_ff, self.dp_ptr, self.dp_start, c[:1],
                                  self.dp_dst, self.dp_tok, R, R, self.x_q8, T, self.scratch, self.parts_gpu, R, R)
        if not allres:
            self.parts_cpu[:R].zero_()

    def _all_resident(self) -> bool:
        """Every expert in a VRAM slot for good (RESIDENT_FAST device plan, nothing pending): nothing can miss."""
        if not (ALLRES_SKIP and RESIDENT_FAST and getattr(self, "devplan", False)) or getattr(self, "pending", None):
            return False
        if not getattr(self, "_allres_zeroed", False):   # parts_cpu must be zero once before it is left alone
            if not bool((self.slot >= 0).all()):
                return False
            self.parts_cpu.zero_()
            self._allres_zeroed = True
        return bool((self.slot >= 0).all())

    def window_loop(self, execs: list[int], ids: torch.Tensor, x: torch.Tensor, T: int):
        """The whole window with the host dispatch from C++: execs = the raw exec handles of the window's segment
        graphs (n_layer + 1, the last is the head). Same work and order as segment + dispatch per layer."""
        k, R = self.k, T * self.k
        if not hasattr(self, "_loop"):
            rec = torch.zeros(self.n_layer, self.MT * k, dtype=torch.int32, pin_memory=True, device="cpu")
            self._loop = (rec, rec.numpy(), [rec[i] for i in range(self.n_layer)],
                          [self.slot_t[i] for i in range(self.n_layer)], [a.data.view(-1) for a in self.arena],
                          [a.gu_type for a in self.arena], [a.d_type for a in self.arena], [a.blob for a in self.arena])
        rec, rec_np, rows, slots, arenas, gu, d, blobs = self._loop
        hits = self.ops.tetnic_window_loop(execs, rows, slots, arenas, gu, d, blobs, self.pool, self.n_embd, self.n_ff,
                                           ids, x, self.x_host, self.parts_host, self.parts_cpu, T, k, self.ptr_host,
                                           self.meta_host, self.ex_ptr, self.ex_meta, self.x_q8, self.scratch,
                                           self.parts_gpu, self.MT * k, self.pool2, self.arena2)
        self._swap_close()
        self.hits[0] += hits
        self.hits[1] += R * self.n_layer
        for layer in range(self.n_layer):
            self.step_ids[layer] = rec_np[layer, :R].astype(np.int64)
            if self.trace is not None:
                self.trace.append(self.step_ids[layer].astype(np.int16))
            u = np.unique(self.step_ids[layer])  # Strata's measure: distinct experts per layer and window
            self.dist_hits[0] += int((self.slot[layer, u] >= 0).sum())
            self.dist_hits[1] += int(u.size)

    def parts(self, T: int) -> torch.Tensor:
        """Inside the next segment: the routed parts [T * k, n_embd] (GPU rows + CPU rows). Graph-capturable."""
        R = T * self.k
        if not self._all_resident():
            self.parts_gpu[:R].add_(self.parts_cpu[:R])
        return self.parts_gpu

    # ---------------------------------------------------------------- per window
    def end_window(self):
        """After a window: publish finished copies, update the heat, admit hot misses (async copies)."""
        if RESIDENT_FAST and getattr(self, "devplan", False) and not self.pending and (self.slot >= 0).all():
            # tetnic 2026-12-13: every expert is resident, so the heat policy has nothing to admit; skip the routing
            # read-back (a stream sync) and the per-layer numpy (hit-rate stats are not counted on this path).
            self.dev_R = 0
            self.sync_slots()
            return
        if getattr(self, "devplan", False):
            self._read_dev_routing()
        try:
            self._end_window()
        finally:
            self.sync_slots()

    def _read_dev_routing(self):
        """The device plan's routing and counts of the last window, for the heat policy and the hit rate."""
        R = self.dev_R
        if not R:
            return
        ids = self.ids_dev[:, :R].cpu().numpy().astype(np.int64)
        counts = self.dp_counts.cpu().numpy().astype(np.int64)
        for layer in range(self.n_layer):
            self.step_ids[layer] = ids[layer]
        tot = counts.sum(axis=0)
        self.dev_stats += tot
        # hit rate by distinct experts per layer and window (Strata's measure): resident groups / all looked up
        groups, _, gathered, dropped = (int(v) for v in tot)
        self.hits[0] += groups - gathered
        self.hits[1] += groups + dropped
        self.dev_R = 0

    def _end_window(self):
        if not self.n_slots or self.policy.swaps <= 0:
            return
        E = self.n_expert
        self.end_window_publish()
        ids = np.concatenate([layer * E + s for layer, s in enumerate(self.step_ids)])
        np.add.at(self.heat, ids, 1.0)
        self.n_windows += 1
        if HIT_LOG and self.n_windows % HIT_LOG == 0:
            h, n = self.dist_hits[0] - self._hit_mark[0], self.dist_hits[1] - self._hit_mark[1]
            if n:
                print(f"[strata store] hit rate {h / n:.1%} over the last {HIT_LOG} windows ({h} of {n} distinct "
                      f"experts resident); {self.swaps_done} swapped in so far", flush=True)
            self._hit_mark = list(self.dist_hits)
        in_flight = np.concatenate([p for _, _, p in self.pending]) if self.pending else np.empty(0, np.int64)
        busy = np.concatenate([s for _, s, _ in self.pending]) if self.pending else np.empty(0, np.int64)
        if CACHE_RULE == "strata":
            if self.n_windows % CACHE_EVERY:
                return
            new, victims = self._choose_per_layer(in_flight, busy)
            self.heat *= self.policy.decay
            self._admit(new, victims)
            return
        if self.n_windows % self.policy.decay_every == 0:
            self.heat *= self.policy.decay
        miss = np.unique(ids[self.slot.reshape(-1)[ids] < 0])
        if in_flight.size:
            miss = miss[~np.isin(miss, in_flight)]
        if not miss.size:
            return
        miss = miss[np.argsort(-self.heat[miss], kind="stable")][:self.policy.swaps]
        cand_all = np.flatnonzero(self.slot_owner[:self.n_slots] >= 0)
        if busy.size:
            cand_all = cand_all[~np.isin(cand_all, busy)]
        new_l, vic_l = [], []
        for c in range(len(self.cls_size)):  # a miss replaces a cold resident of its own size class
            miss_c = miss[self.layer_cls[miss // E] == c]
            cand = cand_all[self.slot_cls[cand_all] == c]
            n = min(miss_c.size, cand.size)
            if n == 0:
                continue
            cold = cand[np.argpartition(self.heat[self.slot_owner[cand]], n - 1)[:n]] if n < cand.size else cand
            cold = cold[np.argsort(self.heat[self.slot_owner[cold]], kind="stable")]
            ok = self.heat[miss_c[:n]] > self.heat[self.slot_owner[cold]]
            new_l.append(miss_c[:n][ok])
            vic_l.append(cold[ok])
        new = np.concatenate(new_l) if new_l else np.empty(0, np.int64)
        victims = np.concatenate(vic_l) if vic_l else np.empty(0, np.int64)
        self._admit(new, victims)

    def _choose_per_layer(self, in_flight: np.ndarray, busy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """CACHE_RULE "strata": (pairs to admit, the slots they take), best gains first, at most CACHE_SWAPS."""
        E = self.n_expert
        busy_slot = np.zeros(max(self.n_slots, 1), dtype=bool)
        busy_slot[busy] = True
        flying = np.zeros(self.n_layer * E, dtype=bool)
        flying[in_flight] = True
        gains, news, vics = [], [], []
        for layer in range(self.n_layer):
            h = self.heat[layer * E:(layer + 1) * E]
            si = self.slot_index[layer]
            res = si >= 0
            cand = np.flatnonzero(~res & (h >= CACHE_MIN_USE) & ~flying[layer * E:(layer + 1) * E])
            vict = np.flatnonzero(res)
            vict = vict[~busy_slot[si[vict]]]
            n = min(cand.size, vict.size)
            if n == 0:
                continue
            cand = cand[np.argsort(-h[cand], kind="stable")[:n]]
            vict = vict[np.argsort(h[vict], kind="stable")[:n]]
            g = h[cand] - h[vict]  # non-increasing: the hottest candidate meets the coldest resident first
            k = n if (g >= CACHE_MIN_GAIN).all() else int(np.argmin(g >= CACHE_MIN_GAIN))
            gains.append(g[:k])
            news.append(layer * E + cand[:k])
            vics.append(si[vict[:k]])
        if not gains:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        g = np.concatenate(gains)
        top = np.argsort(-g, kind="stable")[:self.policy.swaps]
        return np.concatenate(news)[top], np.concatenate(vics)[top]

    def _admit(self, new: np.ndarray, victims: np.ndarray):
        """The victims' slots take the new pairs: unpublished now, copied (deferred into the next window loop, or on
        the copy stream now), published once copied."""
        E = self.n_expert
        if not new.size:
            return
        for i in victims.tolist():  # unpublish first: the next window must not read a slot being overwritten
            self._unpublish(int(self.slot_owner[i]))
        main_done = torch.cuda.Event()
        main_done.record()  # the copies wait for every kernel that may still read a victim slot
        self.copy_stream.wait_event(main_done)
        if self.swap_defer and CXX_LOOP:
            dst, src, nb = [], [], []
            for i, pr in zip(victims.tolist(), new.tolist()):
                a = self.arena[pr // E]
                dst.append(self.row(i).data_ptr())
                src.append(a.data[pr % E].data_ptr())
                nb.append(a.blob)
                self.slot_owner[i] = pr
            self.ops.tetnic_swap_queue(self.copy_stream.cuda_stream, dst, src, nb, self.swap_defer)
            self._swap_open = (victims, new)
            self.swaps_done += int(new.size)
            return
        with torch.cuda.stream(self.copy_stream):
            for i, pr in zip(victims.tolist(), new.tolist()):
                a = self.arena[pr // E]
                self.row(i)[:a.blob].copy_(a.data[pr % E], non_blocking=True)
                self.slot_owner[i] = pr
            ev = torch.cuda.Event()
            ev.record()
        self.pending.append((ev, victims, new))
        self.swaps_done += int(new.size)

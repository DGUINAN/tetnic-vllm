# SPDX-License-Identifier: Apache-2.0
"""Flash-Next one-sequence decode on the vendored Strata kernels (STRATA-DESIGN steps 3-5).

The order of Strata's reference/layer.cpp with --native: the fused hyper-connection read (the previous half's write
folded in), the GDN or QSA mixer, the FFN read, the native router, the shared expert, the routed experts and the
combine; PLE at layer 1; the head mix and the native head.

A window is T consecutive positions (1 = plain decode; the real token plus T-1 drafts = a speculative verify) in
n_layer + 1 segments with the routed-expert dispatch between them. Segment L finishes layer L-1 (combine) and runs
layer L up to its router and shared expert, every projection over the T rows at once and the sequential parts (the
QSA K/V and indexer appends and attention, the GDN conv and recurrence, PLE) row by row. The dispatch reads the
routing on the host, launches the VRAM-resident experts (an adaptive slot cache) on the GPU and runs the rest on the
CPU pool meanwhile, one job per distinct expert over all the rows that picked it. Every per-window input lives in
fixed device buffers, so the segments are the same code eagerly and as CUDA graphs (graphs=True: one graph per
segment per T).

GDN runs Strata's fused kernels: one token = conv+L2, alpha/beta, recurrence+norm, each one launch, writing the state;
a window = their verify halves, which read the conv history and SSM state but never write them, and commit(a) then
replays the first a rows from the inputs the window kept (gdn_conv_commit + gdn_step_norm_multi with n_keep, one
captured graph per T). Rejected rows leave K/V cells that later appends overwrite; the small remaining state (the
QSA indexer's pooling, PLE history) is restored from a checkpoint and the accepted rows' updates replayed.
This is the parity reference for the vLLM model class that follows, not a server path: one sequence.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import os
import re
import warnings
import time
from pathlib import Path

import numpy as np
import torch

from vllm.models.strata_moe.expert_store import (strata_profile_for,
    CXX_LOOP,
    TieredExpertStore,
    load_arenas,
    read_strata_profile,
)

from .loader import FlashNextGGUF

EPS = 1e-6
IQ4_XS = 23
PROF = os.environ.get("VLLM_STRATA_RUNNER_PROF") == "1"  # host-side time split per window
# tetnic 2026-12-13: per-segment GPU time of the target window with CUDA events (no profiler attached; nsys with
# per-node graph tracing crashed the engine on the V100). N = print a summary every N windows of T rows; 0 = off.
SEG_TIMER = int(os.environ.get("VLLM_STRATA_SEG_TIMER", "0"))
# tetnic: a window's host inputs (tokens, QSA steps, positions, PLE rows) from one C++ call (tetnic_window_inputs) instead
# of the per-row Python; 0 = the Python path.
CXX_INPUTS = os.environ.get("VLLM_STRATA_CXX_INPUTS", "1") == "1"
# Strata's opt-in kernel paths, on unless set (read by the ops at call time): the Volta table mmvq / fused hyper-connection
# (STRATA_SM70_TABLE, PR 1401; Strata's V100 runs use it), the split hyper-connection reads, the fused q path and the
# 256-wide AVX2 K-quant CPU rows. V100, UD-Q4_K_XL, 3 interleaved rounds: logits bitwise equal; verify window mean
# 63.6 -> 61.2 ms with all four (the Volta table alone 62.9, within noise). STRATA_GR_V3 changes the logits: left off.
for _k in ("STRATA_SM70_TABLE", "STRATA_GR_SPLIT", "STRATA_QFUSE", "STRATA_KQ256"):
    os.environ.setdefault(_k, "1")
# Projections the kernels read as BF16 that some GGUFs (Unsloth's UD-Q*_K_XL) store as Q8_0: dequantized at load
# with round-to-nearest-even, as Strata's iq_pack.py --compat-bf16 does (195 tensors, ~1.2 GiB of BF16), plus the PLE
# key (Strata reads it natively; one BF16 form serves the decode block and the batched prompt path here).
COMPAT_BF16 = re.compile(r"(hc_(attn|ffn)_(down|up)|output_hc_(down|up)|ple_(value|key))\.weight$")
# The kernels read these as BF16 (AS_BF16) or F16 (AS_F16); the GSQ files store them so, Unsloth's as F32 (routers,
# hyper-connection injects, DeltaNet alpha/beta, the PLE conv). Converted at load (round-to-nearest-even), as Strata's
# packer and loader do.
AS_BF16 = re.compile(r"(ffn_gate_inp(_shexp)?|hc_(attn|ffn)_inject|ssm_(alpha|beta))\.weight$")
AS_F16 = re.compile(r"ple_conv1d\.weight$")
# The fc hyper-connection projectors some GGUFs pack as ONE combined down+inject blob ((260, 8192) = 256 down + 4
# inject rows): the kernels read the two halves as separate flat BF16 keys (…down.weight / …inject.weight), so the
# loader dequantizes the blob and splits it. Unsloth's UD-Q*_K_XL store these Q8_0 (blk 0-39) or Q5_K (blk 40).
_HC_COMBINED = re.compile(r"^blk\.(\d+)\.hc_(attn|ffn)_(down_inject|up)\.weight$")


def _q8_0_to_bf16(raw: torch.Tensor) -> torch.Tensor:
    """GGUF Q8_0 blocks (f16 scale + 32 int8) -> flat BF16."""
    b = raw.view(-1, 34)
    scale = b[:, :2].contiguous().view(torch.float16).float()
    q = b[:, 2:].contiguous().view(torch.int8).float()
    return (q * scale).reshape(-1).to(torch.bfloat16)


# ggml kvalues_iq4nl: an IQ4_NL value is d * table[nibble] (block = f16 d + 16 bytes; element j = low nibble of qs[j],
# element j+16 = high nibble). Claude 12-09: for GGUFs (bartowski Flash-Next IQ4_NL) that store the BF16-read
# projectors (hc_*, ple_*) as IQ4_NL. f32 multiply, single RNE cast to BF16 (dequantize_row_iq4_nl).
_IQ4NL_TABLE = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _iq4_nl_to_bf16(raw: torch.Tensor) -> torch.Tensor:
    """GGUF IQ4_NL blocks (f16 scale + 16 nibble bytes = 32 values) -> flat BF16."""
    b = raw.view(-1, 18)
    d = b[:, :2].contiguous().view(torch.float16).float()
    qs = b[:, 2:].to(torch.int64)
    lut = torch.tensor(_IQ4NL_TABLE, dtype=torch.float32, device=raw.device)
    v = torch.cat((lut[qs & 0xF], lut[qs >> 4]), dim=1)
    return (v * d).reshape(-1).to(torch.bfloat16)


def _q8_0_rows_to_bf16(raw: torch.Tensor) -> torch.Tensor:
    """GGUF Q8_0 blob (`raw` = rows x 8192 elems, 256 blocks x 34 B per row) -> (rows, 8192) BF16."""
    rows = raw.numel() // 8704
    b = raw.view(rows, 256, 34)
    d = b[:, :, :2].contiguous().view(torch.float16).float().view(rows, 256)
    q = b[:, :, 2:].contiguous().view(torch.int8).float()
    return (q * d.unsqueeze(-1)).reshape(rows, 8192).to(torch.bfloat16)


def _q5_k_rows_to_bf16(raw: torch.Tensor) -> torch.Tensor:
    """GGUF Q5_K blob (`raw` = rows x 8192 elems, 32 blocks x 176 B per row) -> (rows, 8192) BF16.

    Mirrors dequantize_row_q5_K + get_scale_min_k4 (ggml-quants.c) op-for-op: f32 multiply then f32 subtract per
    element, bit masks u1/u2 advancing x4 per 64-elem group, and the ONLY rounding is the single final RNE cast,
    so three loads of the same bytes are bitwise-identical."""
    rows = raw.numel() // 5632
    b = raw.view(rows, 32, 176)
    d = b[:, :, :2].contiguous().view(torch.float16).float()
    m0 = b[:, :, 2:4].contiguous().view(torch.float16).float()
    scb = b[:, :, 4:16]
    qh = b[:, :, 16:48]
    ql = b[:, :, 48:176].view(rows, 32, 4, 32)
    dev = raw.device

    def gs(j: int):
        """get_scale_min_k4(j): the 6-bit-packed (scale, min) codes of sub-block j."""
        if j < 4:
            return scb[:, :, j] & 63, scb[:, :, j + 4] & 63
        return ((scb[:, :, j + 4] & 15) | ((scb[:, :, j - 4] >> 6) << 4)), \
               ((scb[:, :, j + 4] >> 4) | ((scb[:, :, j] >> 6) << 4))

    lo_m = torch.tensor([1, 4, 16, 64], device=dev, dtype=torch.uint8).view(1, 1, 4, 1)
    hi_m = torch.tensor([2, 8, 32, 128], device=dev, dtype=torch.uint8).view(1, 1, 4, 1)
    qlo = (ql & 15).float() + 16.0 * ((qh.unsqueeze(2) & lo_m) != 0)
    qhi = (ql >> 4).float() + 16.0 * ((qh.unsqueeze(2) & hi_m) != 0)
    d = d.view(rows, 32)
    m0 = m0.view(rows, 32)
    out = torch.empty(rows, 32, 8, 32, device=dev, dtype=torch.float32)
    for gb in range(4):
        sc_l, mn_l = gs(2 * gb)
        sc_h, mn_h = gs(2 * gb + 1)
        d1 = d * sc_l.float()
        m1 = m0 * mn_l.float()
        d2 = d * sc_h.float()
        m2 = m0 * mn_h.float()
        out[:, :, 2 * gb] = d1.unsqueeze(-1) * qlo[:, :, gb] - m1.unsqueeze(-1)
        out[:, :, 2 * gb + 1] = d2.unsqueeze(-1) * qhi[:, :, gb] - m2.unsqueeze(-1)
    return out.reshape(rows, 8192).to(torch.bfloat16)
# rows mode: CUDA graph sets kept per (T, the rows' state slots), least recently used dropped beyond this; 0 = eager
ROW_GRAPHS = int(os.environ.get("VLLM_STRATA_ROW_GRAPHS", "16"))
PROFILE = os.environ.get("VLLM_STRATA_EXPERT_PROFILE", "/opt/Strata/data/expert-profile.bin")
# tetnic: KV streaming for the QSA layers (Strata's --kv-resident, from its intent; FLASHNEXT-LONGCTX.md): the own
# state's authoritative K/V in pinned host memory, VRAM holding this many cells per QSA layer as a page cache that a
# decode step fills with the blocks its selection names (kv_stream_resolve, inside the graphs). 0 = all in VRAM.
KV_RESIDENT = int(os.environ.get("VLLM_STRATA_KV_RESIDENT", "0"))
KV_DEBUG = int(os.environ.get("VLLM_STRATA_KV_DEBUG", "0"))  # 1: report unresident selected cells (eager)


@dataclasses.dataclass
class RowState:
    """One request's state for a row of a multi-request batch (the vLLM model fills these from its caches): per GDN
    layer {conv, ssm}, per QSA layer {k_q, v_q, k_s, v_s, table, tail, dead, pooled, block_pos}, the PLE history, and
    the last two tokens before the row's token (the PLE n-gram)."""
    gdn: dict
    qsa: dict
    ple_hist: torch.Tensor
    ple_prev: tuple[int, int] = (-1, -1)


def _ops():
    import vllm._strata_C  # noqa: F401, PLC0415

    return torch.ops._strata_C


# tetnic 2026-12-13: on V100 every memory-bound kernel pays ~8 us of ramp-up/drain (in a graph: one 32 MB read 42 us,
# the same bytes as 8 kernels of 4 MB 97 us), so independent chains run side by side. Bitwise the same outputs (same
# kernels, same inputs; checked on 3 segments); serving A/B ai-3 (1290/1107): K=0 75.5 -> 81 tok/s, MTP-4 +3-5%,
# GREEDY PASS. =0 turns either off.
SHEXP_SIDE = os.environ.get("VLLM_STRATA_SHEXP_SIDE", "1") == "1"
BLOCK_SIDE = os.environ.get("VLLM_STRATA_BLOCK_SIDE", "1") == "1"
XFFN_DIRECT = os.environ.get("VLLM_STRATA_XFFN_DIRECT", "1") == "1"
# The window's hyper-connection reads take the GGUF's Q8_0 projections as stored (half the bytes of the BF16 copy,
# and the file's own values, not a rounding of them) when the GGUF has them; 0 reads the BF16 copy.
HC_Q8 = os.environ.get("VLLM_STRATA_HC_Q8", "0") == "1"

class FlashNextRunner:
    def __init__(self, path: str, device: str = "cuda", max_cells: int = 4096, pool_workers: int = 0,
                 layers: int | None = None, gpu_experts: int | None = None, vram_headroom_mib: int = 768,
                 graphs: bool = False, max_t: int = 1, own_cells: int | None = None):
        """gpu_experts: VRAM slots for the profile's hottest experts (None = as many as fit, leaving
        vram_headroom_mib free; 0 = every expert on the CPU pool). graphs: replay the segments as CUDA graphs.
        max_t: the longest window (1 = plain decode; 1 + drafts for speculative verify, at most 8).
        own_cells: the K/V cells of the runner's own one-sequence state (default max_cells). A server whose requests'
        states are bound from vLLM's cache (bound()) sets it small: that state is then never read, and its pages
        (max_cells of them per attention layer, the size of the server's whole KV pool) go to the expert cache.
        Windows and prompts on the unbound state past own_cells raise."""
        self._side, self._side_pending = None, False   # VLLM_STRATA_SHEXP_SIDE (tetnic 2026-12-13)
        self._sides = []   # VLLM_STRATA_BLOCK_SIDE: side streams of the block branches
        self.head_logits = True   # the head segment's vocab GEMV into self.logits (vLLM turns it off)
        self.ops = ops = _ops()
        if not ops.cpu_experts_available():
            raise RuntimeError("_strata_C was built without the CPU experts (VLLM_STRATA_GGML_DIR)")
        if not 1 <= max_t <= 8:
            raise ValueError("max_t must be 1..8 (a CPU expert job serves at most 8 tokens)")
        self.fn = fn = FlashNextGGUF(path)
        self.c = c = fn.config
        self.dev = device
        self.n_layer = c.n_layer if layers is None else layers
        self.max_cells = max_cells
        self.own_cells = min(max_cells, own_cells or max_cells)
        self.MT = max_t
        # --native: pinned MMVF hyper-connection, native PLE value / post-ops, native shared gate; RoPE: none scaling
        ops.set_native_precision(True, False, True, True, True)
        ops.rope_scaling_set(0, c.rope_base, 1.0, 0.0, float(c.context_length), 0.0, 1.0, 32.0, 1.0)
        self.qs = [c.n_head, c.n_head_kv, c.head_dim, c.n_rot, c.idx_n_head, c.idx_dim,
                   c.compress_ratios[next(i for i, r in enumerate(c.compress_ratios) if r)], c.idx_top_k, 4]
        self.idx_block = self.qs[6]
        self.cap = c.idx_top_k + self.idx_block - 1
        self.max_blocks = max_cells // self.idx_block + 2
        gib = lambda: torch.cuda.memory_allocated(self.dev) / 2**30  # noqa: E731
        m0 = gib()
        self._load_dense()
        m1 = gib()
        self._init_state()
        if max_t > 1:  # before the expert cache takes the free VRAM
            self.ckpt = [torch.empty_like(t) for t in self._recurrent()]
        m2 = gib()
        self._load_experts(pool_workers, gpu_experts, vram_headroom_mib)
        print(f"[strata runner] VRAM: dense weights {m1 - m0:.2f} GiB, own state + window buffers {m2 - m1:.2f} GiB, "
              f"expert cache + its buffers {gib() - m2:.2f} GiB; free after {torch.cuda.mem_get_info()[0] / 2**30:.2f} "
              f"GiB", flush=True)
        self.prof = {"step": 0.0, "steps": 0}
        self.graphs = None
        self.row_graphs: collections.OrderedDict = collections.OrderedDict()  # (T, key) -> segment graphs
        self.row_commit: dict = {}  # (T, key) -> the GDN commit graph of that slot set (T > 1)
        self._win_key = None
        self.row_seen: dict = {}  # (T, key) -> sightings before a capture
        self.row_pool = None
        self._ple_table_t = None
        self._execs: dict[int, list[int]] = {}  # id(graph set) -> raw exec handles (graph sets live as long as the runner)
        # tetnic 2026-12-13, DFlash2: the attention input (the HC-mixed block input) of selected blocks for an external
        # drafter. _segment copies into the fixed buffer `taps` (graph-safe, rows 0..T-1 of the window); the prompt
        # path writes straight into tap_out at tap_base + the chunk's row offset. Set by set_taps() before any capture.
        self.taps = None
        self.tap_idx: dict[int, int] = {}
        self.tap_out = None
        self.tap_base = 0
        if graphs:
            self._capture()

    def set_taps(self, layers, out: torch.Tensor):
        """DFlash2 (tetnic 2026-12-13): capture the attention input of `layers` (block ids) for every row; `out` is the
        caller's [len(layers), rows, n_embd] buffer for the prompt path."""
        if self.graphs or self.row_graphs:
            raise RuntimeError("set_taps() after a graph capture: the captured segments would not copy the taps")
        self.tap_idx = {int(layer): k for k, layer in enumerate(layers)}
        self.taps = torch.zeros(len(self.tap_idx), self.MT, self.c.n_embd, dtype=torch.float32, device=self.dev)
        self.tap_out = out

    # ---------------------------------------------------------------- weights
    def _load_dense(self):
        self.w = {}
        self.w_q8: dict[str, torch.Tensor] = {}  # HC_Q8: GGUF name -> its Q8_0 bytes on the device
        for name in self.fn.dense_names():
            if name == "per_layer_token_embd.weight":
                continue
            self._load_name(name)
        # tetnic 2026-12-09, VLLM_STRATA_MTP_GGUF: the MTP (nextn) layer from another GGUF of the same model, e.g.
        # unsloth's standalone mtp-Qwen4-35B-A3B-Q5_K.gguf with Qwen's updated MTP weights (12-07): its blk.<L>.*
        # tensors replace the served GGUF's, loaded by the same rules; the drafter reads its experts from it too
        self.mtp_g = None
        mtp_path = os.environ.get("VLLM_STRATA_MTP_GGUF")
        if mtp_path:
            from .gguf_index import GGUFIndex  # noqa: PLC0415
            nextn = [n for n in self.w if n.endswith(".nextn.eh_proj.weight")]
            if not nextn:
                raise ValueError("VLLM_STRATA_MTP_GGUF: the served GGUF has no nextn (MTP) layer to replace")
            pre = nextn[0][:nextn[0].index("nextn.")]
            g2, main_g = GGUFIndex(mtp_path), self.fn.g
            names = [n for n in g2.tensors if n.startswith(pre) and "_exps." not in n]
            for n in names:
                if n in self.w and main_g.info(n).shape != g2.info(n).shape:
                    raise ValueError(f"VLLM_STRATA_MTP_GGUF: {n} shape {g2.info(n).shape} != {main_g.info(n).shape}")
            self.fn.g = g2
            try:
                for n in names:
                    self._load_name(n)
            finally:
                self.fn.g = main_g
            self.mtp_g = g2
            print(f"[strata runner] MTP layer {pre} from {mtp_path}: {len(names)} dense tensors (+ its experts)",
                  flush=True)
        self.ple_fmt, self.ple_rows = self.fn.ple_table()
        if os.environ.get("VLLM_STRATA_PLE_PREFETCH", "1") == "1":
            self.fn.ple_prefetch()

    def _load_name(self, name: str):
        t = self.fn.g.info(name)
        if t.type_name == "F32" and AS_BF16.search(name):
            self.w[name] = self.fn.tensor(name).contiguous().to(torch.bfloat16).to(self.dev).reshape(-1)
        elif t.type_name == "F32" and AS_F16.search(name):
            self.w[name] = self.fn.tensor(name).contiguous().to(torch.float16).to(self.dev).reshape(-1)
        elif t.type_name in ("F32", "F16", "BF16"):
            self.w[name] = self.fn.tensor(name).contiguous().to(self.dev).reshape(-1)
        elif (mt := _HC_COMBINED.match(name)) is not None:
            # fc hyper-connection projector: the GGUF stores it as one blob the kernel never reads. Dequantize
            # (Q8_0 blk 0-39 / Q5_K blk 40) and either split down_inject -> (down, inject) flat half-keys or
            # keep the combined up blob under its GGUF name. f32 math, single RNE cast to BF16 per tensor.
            raw = self.fn.g.raw(name)
            if t.type_name == "Q8_0":
                f16 = _q8_0_rows_to_bf16(raw)
                if HC_Q8:
                    self.w_q8[name] = raw.to(self.dev)
            elif t.type_name == "Q5_K":
                f16 = _q5_k_rows_to_bf16(raw)
            elif t.type_name == "IQ4_NL":
                f16 = _iq4_nl_to_bf16(raw)
            else:
                raise KeyError(f"hc projector {name} is unexpected quant {t.type_name}")
            if mt.group(3) == "down_inject":
                base = f"blk.{mt.group(1)}.hc_{mt.group(2)}_"
                flat = f16.reshape(-1)
                n_down = self.c.hc_lr * self.c.hc * self.c.n_embd   # hc_lr rows, then hc inject rows
                self.w[base + "down.weight"] = flat[:n_down].contiguous().to(self.dev)
                self.w[base + "inject.weight"] = flat[n_down:].contiguous().to(self.dev)
            else:
                self.w[name] = f16.reshape(-1).contiguous().to(self.dev)
        elif (mt := re.match(r"^blk\.(\d+)\.ssm_beta_alpha\.weight$", name)) is not None:
            # GDN's ssm beta+alpha packed as one [n_embd, 2*hv] Q8_0 tensor (llama.cpp SSM_BETA_ALPHA_CAT): the
            # first hv columns are beta, the next hv alpha. Dequantize (f16 scales, single RNE cast per tensor)
            # and split at the col boundary so the kernels' flat BF16 …ssm_beta.weight / …ssm_alpha.weight keys
            # both resolve (the packed blob has no 8192-cols-per-row stride, so _q8_0_to_bf16 + explicit view).
            if t.type_name != "Q8_0":
                raise KeyError(f"{name} is unexpected quant {t.type_name}")
            # ggml ne = [n_embd, 2*hv]: 2*hv OUTPUT rows of n_embd inputs; rows [0, hv) beta, [hv, 2hv) alpha
            # (llama.cpp build_layer_attn_linear views beta at offset 0, alpha at hv). Claude 12-09: the old
            # .view(n_embd, 2hv) column split mixed the two and broke every GDN layer.
            hv = self.c.ssm_heads
            m = _q8_0_to_bf16(self.fn.g.raw(name)).view(2 * hv, self.c.n_embd)
            base = f"blk.{mt.group(1)}.ssm_"
            self.w[base + "beta.weight"] = m[:hv].reshape(-1).contiguous().to(self.dev)
            self.w[base + "alpha.weight"] = m[hv:].reshape(-1).contiguous().to(self.dev)
        elif (mt := re.match(r"^blk\.(\d+)\.attn_qkv_gate\.weight$", name)) is not None:
            # GDN's qkv+gate packed as one [n_embd, 8192+4096] Q8_0 tensor (llama.cpp ATTN_QKV_GATE): the first
            # 256 Q8_0 blocks per row (8192 cols) are qkv, the last 128 (4096 cols) the gate. Split at the byte
            # boundary with no dequantize — the halves stay Q8_0 under their kernel keys …attn_qkv.weight /
            # …attn_gate.weight (the kernels read them as raw rows, so this mirrors the GC the packer did).
            if t.type_name != "Q8_0":
                raise KeyError(f"{name} is unexpected quant {t.type_name}")
            raw = self.fn.g.raw(name)
            # ggml ne = [n_embd, n_qkv + n_z]: OUTPUT rows of n_embd inputs (n_embd/32 Q8_0 blocks of 34 B);
            # the first n_qkv rows are qkv, the last n_z = ssm_inner rows z (llama.cpp build_qkvz). Claude 12-09:
            # the old split cut every row's bytes at 8192 columns, the wrong axis.
            c = self.c
            n_z = c.ssm_inner
            b = raw.view(-1, (c.n_embd // 32) * 34)
            n_qkv = b.shape[0] - n_z
            if n_qkv != 2 * c.ssm_groups * c.ssm_state + c.ssm_inner:
                raise ValueError(f"{name}: {b.shape[0]} rows, expected qkv {2 * c.ssm_groups * c.ssm_state + n_z} + z {n_z}")
            base = f"blk.{mt.group(1)}.attn_"
            self.w[base + "qkv.weight"] = (8, b[:n_qkv].reshape(-1).contiguous().to(self.dev))
            self.w[base + "gate.weight"] = (8, b[n_qkv:].reshape(-1).contiguous().to(self.dev))
        elif t.type_name == "Q8_0" and COMPAT_BF16.search(name):
            self.w[name] = _q8_0_to_bf16(self.fn.g.raw(name)).to(self.dev)
        elif t.type_name == "IQ4_NL" and COMPAT_BF16.search(name):
            self.w[name] = _iq4_nl_to_bf16(self.fn.g.raw(name)).to(self.dev)
        elif COMPAT_BF16.search(name) and t.type_name not in ("F32", "F16", "BF16"):
            # the kernels read these flat BF16: a raw quantized blob stored here would be read as BF16 garbage
            raise KeyError(f"{name}: BF16-read tensor stored as unsupported quant {t.type_name}")
        else:
            self.w[name] = (t.type_id, self.fn.g.raw(name).to(self.dev))

    def _load_experts(self, workers: int, gpu_experts: int | None, headroom_mib: int):
        c = self.c
        arenas = load_arenas(self.fn.expert_arena, self.n_layer)
        self.store = TieredExpertStore(self.ops, arenas, c.n_embd, c.n_ff, c.n_expert, c.n_expert_used, self.MT,
                                       self.dev, gpu_experts, headroom_mib, strata_profile_for(PROFILE, self.n_layer, c.n_expert),
                                       pool_workers=workers)

    @property
    def prof(self) -> dict:
        return self._prof

    @prof.setter
    def prof(self, v: dict):  # resetting the runner's counters resets the store's too
        self._prof = v
        self.store.prof = dict.fromkeys(self.store.prof, 0.0)

    # the store's counters, under the names the tools use
    n_gpu_experts = property(lambda self: self.store.n_slots)
    ex_hits = property(lambda self: self.store.hits, lambda self, v: setattr(self.store, "hits", v))
    swaps_done = property(lambda self: self.store.swaps_done)
    trace = property(lambda self: self.store.trace, lambda self, v: setattr(self.store, "trace", v))

    def close(self):
        if getattr(self, "prefiller", None) is not None:
            self.prefiller.close()
        store = getattr(self, "store", None)
        if store is not None:
            store.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown: the op library may already be gone
            pass

    # ---------------------------------------------------------------- state
    def stream_pools(self, n_cells: int, resident_cells: int) -> dict:
        """One QSA layer's streamed K/V (the KV host tier): the home of all n_cells cells is pinned, device-mapped
        host memory (identity layout, int8 codes + FP16 scales); VRAM holds resident_cells of them in slots; the
        table maps a 4-cell block to its slot (-1 = not resident) and kv_stream_resolve keeps it current."""
        c, d = self.c, self.dev
        n_pages = -(-n_cells // 4)
        n_slots = resident_cells // 4
        need = self.min_stream_slots()
        if not need <= n_slots < n_pages:
            raise ValueError(f"KV host tier: {resident_cells} resident cells for {n_cells}: need {4 * need} <= "
                             f"resident < max cells (one window of {self.MT} rows can select {need} blocks)")
        page = c.n_head_kv * 4 * c.head_dim
        kq = torch.zeros(n_slots * page, dtype=torch.int8, device=d)
        hk = torch.zeros(n_pages * page, dtype=torch.int8, device="cpu", pin_memory=True)  # vLLM sets cuda default
        st = {"k_q": kq, "v_q": torch.zeros_like(kq),
              "k_s": torch.zeros(kq.numel() // 64, dtype=torch.float16, device=d),
              "v_s": torch.zeros(kq.numel() // 64, dtype=torch.float16, device=d),
              "table": torch.full((n_pages,), -1, dtype=torch.int32, device=d),
              "host": (hk, torch.zeros_like(hk, pin_memory=True),
                       torch.zeros(hk.numel() // 64, dtype=torch.float16, device="cpu", pin_memory=True),
                       torch.zeros(hk.numel() // 64, dtype=torch.float16, device="cpu", pin_memory=True)),
              "map": torch.zeros(self.ops.kv_stream_map_ints(n_slots), dtype=torch.int32, device=d),
              "n_slots": n_slots}
        self.ops.kv_stream_reset(st["table"], st["map"], n_slots)
        return st

    def min_stream_slots(self) -> int:
        """The fewest VRAM slots a streamed layer may have: one kv_stream_resolve call places every block the
        window's rows select (up to MT x the selection's blocks, +1 each for a cap not on a block boundary) and
        never evicts a slot the same call uses, so fewer slots leave selected blocks unmapped (the attention then
        reads slot -1). 2026-11-01: 4,096 resident cells (1,024 slots) under 4-row MTP windows (cap 2,051 = 514
        blocks per row) left up to 64 cells per row unresident: greedy output varied run to run. Also at least the
        sweep's 1,024 (Strata enforces 5,120)."""
        return max(1024, self.MT * (-(-self.cap // 4) + 1))

    def _init_state(self):
        c, d, MT = self.c, self.dev, self.MT
        f = lambda *s: torch.zeros(*s, device=d)  # noqa: E731
        S, hk, hv = c.ssm_state, c.ssm_groups, c.ssm_heads
        self.C = C = 2 * hk * S + hv * S
        self.gdn, self.qsa, self.save = {}, {}, {}
        self._own_qsa = self.qsa
        n_pages = max(1, self.own_cells // 4)
        n_slots = KV_RESIDENT // 4 if 0 < KV_RESIDENT // 4 < n_pages else 0
        if 0 < n_slots < self.min_stream_slots():  # see min_stream_slots
            raise ValueError(f"VLLM_STRATA_KV_RESIDENT={KV_RESIDENT}: streaming needs at least "
                             f"{4 * self.min_stream_slots()} cells")
        page = c.n_head_kv * 4 * c.head_dim
        for layer in range(self.n_layer):
            if c.is_attention(layer):
                kq = torch.zeros((n_slots or n_pages) * page, dtype=torch.int8, device=d)
                self.qsa[layer] = {
                    "k_q": kq, "v_q": torch.zeros_like(kq),
                    "k_s": torch.zeros(kq.numel() // 64, dtype=torch.float16, device=d),
                    "v_s": torch.zeros(kq.numel() // 64, dtype=torch.float16, device=d),
                    "table": torch.arange(n_pages, dtype=torch.int32, device=d),
                    "tail": f(self.idx_block - 1, c.idx_dim), "dead": f(c.idx_dim),
                    "pooled": f(self.max_blocks, c.idx_dim),  # block scoring reads max_blocks rows
                    "block_pos": torch.zeros(1, dtype=torch.int32, device=d),
                }
                if n_slots:  # streamed: the table is the residency map, the K/V's home is pinned host memory
                    st = self.qsa[layer]
                    hk = torch.zeros(n_pages * page, dtype=torch.int8, pin_memory=True)
                    st["host"] = (hk, torch.zeros_like(hk, pin_memory=True),
                                  torch.zeros(hk.numel() // 64, dtype=torch.float16, pin_memory=True),
                                  torch.zeros(hk.numel() // 64, dtype=torch.float16, pin_memory=True))
                    st["map"] = torch.zeros(self.ops.kv_stream_map_ints(n_slots), dtype=torch.int32, device=d)
                    st["n_slots"] = n_slots
                    self.ops.kv_stream_reset(st["table"], st["map"], n_slots)
                self.save[layer] = {"idx_raw": f(MT, c.idx_dim)}
            else:
                self.gdn[layer] = {"conv": f(C, c.ssm_conv_kernel - 1), "ssm": f(hv, S, S)}
                self.save[layer] = {"qkv": f(MT, C), "h": f(MT, C), "gate": f(MT, hv), "beta": f(MT, hv),
                                    "z": f(MT, hv * S)}
        n, hc = c.n_embd, c.hc
        self.R = f(MT, hc * n)
        self.mixed, self.block_out, self.x_ffn = f(MT, n), f(MT, n), f(MT, n)
        self.inject, self.inject2 = f(MT, hc), f(MT, hc)
        self.lo, self.rs = f(MT, c.hc_lr), f(MT, hc)
        self.xn = f(MT, hc * n)  # fused_gr_read's normalized-stream scratch over a window
        self.gr_ws = torch.empty(self.ops.gr_workspace_bytes(n, hc, c.hc_lr), dtype=torch.uint8, device=d)
        # fused_gr_supported is a pure capability check (sm_90 wc width for the GR scratch) — CPU init returns False,
        # so on those devices the per-row gr_write/gr_read path below is taken; the fused calls stay for SM90.
        self.gr_fused = bool(self.ops.fused_gr_supported(n, hc, c.hc_lr))
        # tetnic 2026-12-09: fused_gr_check picks this card's read among those its self-test finds bit-identical to the
        # plain one (V100: staged). Nothing called it before, so windows ran the plain read. One token also goes through
        # that read (the scratch is passed); VLLM_STRATA_GR_T1_MULTI=0 keeps the single-token kernels. V100 graphed, per
        # read: Qwen4 T1 31.7 -> 24.8 us, T2 44.4 -> 29.9; Flash-Next T1 38.0 -> 31.6, T2 56.3 -> 38.2.
        if self.gr_fused and str(d).startswith("cuda"):
            self.ops.fused_gr_check()
        self.gr_xn1 = self.gr_fused and os.environ.get("VLLM_STRATA_GR_T1_MULTI", "1") == "1"
        self.ple_hist = f(9 * hc * n)
        self.ple_scratch = torch.empty(self.ops.ple_block_scratch_bytes(c.n_embd), dtype=torch.uint8, device=d)
        self.ple_norm = f(hc * n)
        self.ple_norm_save = f(MT, hc * n)
        self.q8 = torch.empty(self.ops.q8_1_bytes(max(n, c.n_head * c.head_dim, c.ssm_inner, 12288), MT),
                              dtype=torch.uint8, device=d)
        self.attn_scratch = f(self.ops.qsa_decode_attn_scratch_floats(self.cap, self.qs))
        # per-window inputs: [tokens (MT) | QSA steps (MT x 4) | positions per K/V head | per Q head | per indexer head]
        self.n_pos = (c.n_head_kv, c.n_head, c.idx_n_head)
        self.in_len = MT * (5 + sum(self.n_pos))
        self.in_dev = torch.zeros(self.in_len, dtype=torch.int32, device=d)
        self.in_host = torch.zeros(self.in_len, dtype=torch.int32, pin_memory=True, device="cpu")
        self.tok_dev = self.in_dev[:MT]
        self.steps = self.in_dev[MT:5 * MT].view(MT, 4)
        o = 5 * MT
        self.pos_kv = self.in_dev[o:o + MT * c.n_head_kv]
        o += MT * c.n_head_kv
        self.pos_q = self.in_dev[o:o + MT * c.n_head]
        o += MT * c.n_head
        self.pos_i = self.in_dev[o:o + MT * c.idx_n_head]
        self.ple_emb = f(MT, 16 * c.ple_dim)
        self.ple_emb_host = torch.zeros(MT, 16 * c.ple_dim, pin_memory=True, device="cpu")
        # the expert hand-off between segments: router output, its Q8_1 input copy, shared + routed parts
        k = c.n_expert_used
        self.ids = torch.zeros(MT * k, dtype=torch.int32, device=d)
        self.wts = f(MT * k)
        self.shared = f(MT, n)
        self.logits = f(MT, c.vocab)
        self.ckpt = None  # indexer + PLE state checkpoint for windows of T > 1
        self.n_keep = torch.ones(1, dtype=torch.int32, device=d)  # rows a T > 1 window commits (the commit graphs)
        self.n_keep_host = torch.ones(1, dtype=torch.int32, pin_memory=True, device="cpu")
        self.commit_graphs = {}
        self.pos = 0
        self.ple_prev = [-1, -1]
        self.T = 0  # rows of the window in flight (0 = none)
        self.rows: list[RowState] | None = None  # rows of distinct requests (forward_rows), else one sequence

    def reset(self):
        """A new sequence, in place (the captured graphs keep pointing at the same buffers)."""
        for st in list(self.qsa.values()) + list(self.gdn.values()):
            for name, t in st.items():
                if name not in ("table", "host", "map", "n_slots"):
                    t.zero_()
        self.kv_evict()
        for t in (self.R, self.ple_hist, self.ple_norm, self.block_out, self.inject, self.inject2):
            t.zero_()
        self.pos = 0
        self.ple_prev = [-1, -1]
        self.T = 0

    def kv_evict(self):
        """Streamed QSA layers: every block out of the VRAM slots (after a prompt wrote the host copy around them)."""
        for st in self._own_qsa.values():
            if "map" in st:
                self.ops.kv_stream_reset(st["table"], st["map"], st["n_slots"])

    def kv_stream_stats(self) -> dict[int, list[int]]:
        """Streamed QSA layers: [misses, lookups, calls, overflow] per layer (synchronous)."""
        return {layer: self.ops.kv_stream_counters(st["table"], st["map"], st["n_slots"])
                for layer, st in self._own_qsa.items() if "map" in st}

    def _recurrent(self) -> list[torch.Tensor]:
        """What a rejected row changes for good outside GDN (whose window kernels never write their state): the QSA
        indexer's pooling state and the PLE history."""
        out = [self.ple_hist]
        for st in self.qsa.values():
            out += [st["tail"], st["dead"], st["pooled"], st["block_pos"]]
        return out

    # ---------------------------------------------------------------- pieces
    def _mmvq(self, name: str, x: torch.Tensor, n_in: int, n_out: int, T: int, quantize: bool = True,
              out: torch.Tensor | None = None) -> torch.Tensor:
        ty, w = self.w[name]
        if quantize:
            self.ops.quantize_q8_1(x, self.q8, n_in, T)
        y = torch.empty(T, n_out, device=self.dev) if out is None else out
        self.ops.mmvq(ty, w, self.q8, y, n_in, n_out, T)
        return y

    def _bf16(self, name: str, x: torch.Tensor, n_in: int, n_out: int, T: int) -> torch.Tensor:
        y = torch.empty(T, n_out, device=self.dev)
        self.ops.bf16_gemv(x, self.w[name].view(torch.bfloat16), y, n_in, n_out, T)
        return y

    def _hc(self, layer: int, half: str):
        p = f"blk.{layer}.hc_{half}_"
        return (self.w[p + "norm.weight"], self.w[p + "down.weight"].view(torch.bfloat16),
                self.w[p + "up.weight"].view(torch.bfloat16), self.w[p + "inject.weight"].view(torch.bfloat16))

    def _hc_q8(self, layer: int, half: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The half's Q8_0 down+inject and up bytes (HC_Q8), else (None, None): the read takes the BF16 copy."""
        p = f"blk.{layer}.hc_{half}_"
        di, up = self.w_q8.get(p + "down_inject.weight"), self.w_q8.get(p + "up.weight")
        return (di, up) if di is not None and up is not None else (None, None)

    def _fork(self, i: int) -> torch.cuda.Stream:
        """Side stream i, ordered after everything enqueued so far on the current stream (tetnic 2026-12-13)."""
        while len(self._sides) <= i:
            self._sides.append(torch.cuda.Stream(device=self.dev))
        s = self._sides[i]
        s.wait_stream(torch.cuda.current_stream())
        return s

    def _norm_rope(self, x: torch.Tensor, gamma: torch.Tensor, rows: int, cols: int, positions: torch.Tensor):
        self.ops.qsa_rms_norm_weighted(x, gamma, x, cols, rows, EPS)
        self.ops.rope_apply(x, x, rows, cols, self.c.n_rot, positions[:rows])

    def _gdn(self, layer: int, x: torch.Tensor, T: int, out: torch.Tensor | None = None) -> torch.Tensor:
        c, ops, sv = self.c, self.ops, self.save[layer]
        st = self.gdn.get(layer) if self.rows is None else None
        p = f"blk.{layer}."
        S, hk, hv, C = c.ssm_state, c.ssm_groups, c.ssm_heads, self.C
        conv_w, gamma = self.w[p + "ssm_conv1d.weight"], self.w[p + "ssm_norm.weight"]
        w_a, w_b = self.w[p + "ssm_alpha.weight"].view(torch.bfloat16), self.w[p + "ssm_beta.weight"].view(torch.bfloat16)
        dt, ssm_a = self.w[p + "ssm_dt.bias"], self.w[p + "ssm_a"]
        if BLOCK_SIDE and (T == 1 or self.rows is not None):
            y = torch.empty(T, hv * S, device=self.dev)
            gates, betas = torch.empty(T, hv, device=self.dev), torch.empty(T, hv, device=self.dev)
            z = torch.empty(T, c.ssm_inner, device=self.dev)
            s_ab = self._fork(0)
            with torch.cuda.stream(s_ab):
                for j in range(T):
                    ops.fused_gdn_ab(x[j], w_a, w_b, dt, ssm_a, gates[j], betas[j], c.n_embd, hv)
            ops.quantize_q8_1(x, self.q8, c.n_embd, T)
            s_z = self._fork(1)
            with torch.cuda.stream(s_z):
                self._mmvq(p + "attn_gate.weight", x, c.n_embd, c.ssm_inner, T, quantize=False, out=z)
            qkv = self._mmvq(p + "attn_qkv.weight", x, c.n_embd, C, T, quantize=False)
            hs = torch.empty(T, C, device=self.dev)
            for j in range(T):
                sj = self.rows[j].gdn[layer] if self.rows is not None else st
                ops.fused_gdn_conv_l2(sj["conv"], qkv[j], conv_w, hs[j], C, 2 * hk, EPS)
            cur = torch.cuda.current_stream()
            cur.wait_stream(s_ab)
            cur.wait_stream(s_z)
            for j in range(T):
                sj = self.rows[j].gdn[layer] if self.rows is not None else st
                h = hs[j]
                ops.fused_gdn_step_norm(sj["ssm"], h[:hk * S], h[hk * S:2 * hk * S], h[2 * hk * S:], gates[j], betas[j],
                                        z[j], gamma, EPS, y[j], hk, hv)
            return self._mmvq(p + "ssm_out.weight", y, c.ssm_inner, c.n_embd, T, out=out)
        qkv = self._mmvq(p + "attn_qkv.weight", x, c.n_embd, C, T)
        z = self._mmvq(p + "attn_gate.weight", x, c.n_embd, c.ssm_inner, T, quantize=False)  # same x as qkv
        y = torch.empty(T, hv * S, device=self.dev)
        if T == 1 or self.rows is not None:  # one token per state: the state is written here
            for j in range(T):
                sj = self.rows[j].gdn[layer] if self.rows is not None else st
                h = torch.empty(C, device=self.dev)
                ops.fused_gdn_conv_l2(sj["conv"], qkv[j], conv_w, h, C, 2 * hk, EPS)
                gate, beta = torch.empty(hv, device=self.dev), torch.empty(hv, device=self.dev)
                ops.fused_gdn_ab(x[j], w_a, w_b, dt, ssm_a, gate, beta, c.n_embd, hv)
                ops.fused_gdn_step_norm(sj["ssm"], h[:hk * S], h[hk * S:2 * hk * S], h[2 * hk * S:], gate, beta,
                                        z[j], gamma, EPS, y[j], hk, hv)
        else:  # a window: verify halves only (the state is read, not written); commit() replays the kept rows
            sv["qkv"][:T].copy_(qkv)
            sv["z"][:T].copy_(z)
            h, gate, beta = sv["h"][:T], sv["gate"][:T], sv["beta"][:T]
            ops.gdn_conv_l2_multi(st["conv"], qkv, conv_w, h, C, 2 * hk, EPS, T)
            ops.gdn_ab_multi(x, w_a, w_b, dt, ssm_a, gate, beta, c.n_embd, hv, T)
            ops.gdn_step_norm_multi(st["ssm"], h, C, gate, beta, z, gamma, EPS, y, hk, hv, T, None)
        return self._mmvq(p + "ssm_out.weight", y, c.ssm_inner, c.n_embd, T, out=out)

    def _gdn_commit(self, T: int):
        """Every GDN layer keeps the first n_keep (device) rows of the T-row window it verified."""
        c, ops = self.c, self.ops
        S, hk, hv, C = c.ssm_state, c.ssm_groups, c.ssm_heads, self.C
        y = torch.empty(T, hv * S, device=self.dev)
        for layer, st in self.gdn.items():
            sv = self.save[layer]
            ops.gdn_conv_commit(st["conv"], sv["qkv"][:T], C, self.n_keep)
            ops.gdn_step_norm_multi(st["ssm"], sv["h"][:T], C, sv["gate"][:T], sv["beta"][:T], sv["z"][:T],
                                    self.w[f"blk.{layer}.ssm_norm.weight"], EPS, y, hk, hv, T, self.n_keep)

    def _qsa(self, layer: int, x: torch.Tensor, T: int, out: torch.Tensor | None = None) -> torch.Tensor:
        c, ops, qs = self.c, self.ops, self.qs
        sts = [self.rows[j].qsa[layer] for j in range(T)] if self.rows is not None else [self.qsa[layer]] * T
        st = sts[0]
        p = f"blk.{layer}."
        if BLOCK_SIDE:
            return self._qsa_side(layer, x, T, out, sts, st, p)
        idx_raw = self._bf16(p + "indexer.k_proj.weight", x, c.n_embd, c.idx_dim, T)
        self.save[layer]["idx_raw"][:T].copy_(idx_raw)
        nkv = c.n_head_kv * c.head_dim
        ops.quantize_q8_1(x, self.q8, c.n_embd, T)
        kcur = self._mmvq(p + "attn_k.weight", x, c.n_embd, nkv, T, quantize=False)
        vcur = self._mmvq(p + "attn_v.weight", x, c.n_embd, nkv, T, quantize=False)
        self._norm_rope(kcur, self.w[p + "attn_k_norm.weight"], c.n_head_kv * T, c.head_dim, self.pos_kv)
        streamed = self.rows is None and "host" in st
        for j in range(T):
            sj = sts[j]
            if not streamed:
                ops.kv_append_q8_step(sj["k_q"], sj["v_q"], sj["k_s"], sj["v_s"], sj["table"], self.steps[j], kcur[j],
                                      vcur[j], qs)
            ops.qsa_indexer_append(idx_raw[j], self.steps[j], 0, self.w[p + "indexer.k_norm.weight"], EPS, sj["tail"],
                                   sj["dead"], sj["pooled"], sj["block_pos"], self.max_cells, qs)
        q_full = self._mmvq(p + "attn_q.weight", x, c.n_embd, c.n_head * 2 * c.head_dim, T, quantize=False)
        qcur = q_full.view(T, c.n_head, 2 * c.head_dim)[:, :, :c.head_dim].contiguous().view(T, -1)
        self._norm_rope(qcur, self.w[p + "attn_q_norm.weight"], c.n_head * T, c.head_dim, self.pos_q)
        q_idx = self._bf16(p + "indexer.q_proj.weight", x, c.n_embd, c.idx_n_head * c.idx_dim, T)
        self._norm_rope(q_idx, self.w[p + "indexer.q_norm.weight"], c.idx_n_head * T, c.idx_dim, self.pos_i)
        scores = torch.empty(T, self.max_blocks, device=self.dev)
        ids = torch.empty(T, self.cap, dtype=torch.int32, device=self.dev)
        if self.rows is None:  # one sequence: every query scores the same pooled keys
            ops.qsa_block_scores(st["pooled"], st["dead"], q_idx, self.steps[:T], T, self.max_blocks, qs, scores)
            ops.qsa_block_topk(scores, self.steps[:T], T, self.max_blocks, self.cap, qs, ids)
        else:
            for j in range(T):
                sj = sts[j]
                ops.qsa_block_scores(sj["pooled"], sj["dead"], q_idx[j], self.steps[j:j + 1], 1, self.max_blocks, qs,
                                     scores[j])
                ops.qsa_block_topk(scores[j], self.steps[j:j + 1], 1, self.max_blocks, self.cap, qs, ids[j])
        if streamed:
            # the selected blocks into the VRAM slots, THEN the new cells (host copy + slot if resident): a block
            # copied in from the host copy right after this step's kernel wrote a cell there could miss that cell
            # (30 Oct, 3060: append-then-resolve gave KL 0.02-0.06 vs resident with every slot correct afterwards)
            ops.kv_stream_resolve_q8(st["table"], st["map"], st["n_slots"], st["k_q"], st["v_q"], st["k_s"], st["v_s"],
                                     *st["host"], ids, self.steps[:T], T, self.cap, qs)
            for j in range(T):
                ops.kv_append_q8_step_host(st["k_q"], st["v_q"], st["k_s"], st["v_s"], st["table"], self.steps[j],
                                           kcur[j], vcur[j], qs, *st["host"])
            if KV_DEBUG > 2:  # before the attention reads: every selected block's slot must equal its host block
                torch.cuda.synchronize()
                ns = st["n_slots"]
                mp = st["map"].cpu()
                fetched = set(mp[16 + 3 * ns:16 + 3 * ns + int(mp[2])].tolist())
                tab = st["table"].cpu()
                blocks = sorted(set((ids[0, :int(self.steps[0, 3])].long() // 4).tolist()))
                bad = []
                for name, dev, host in zip(("k_q", "v_q", "k_s", "v_s"), (st["k_q"], st["v_q"], st["k_s"], st["v_s"]),
                                           st["host"]):
                    per = dev.numel() // ns
                    d = dev.cpu()
                    for b in blocks:
                        sl = int(tab[b])
                        if sl >= 0 and not torch.equal(d[sl * per:(sl + 1) * per], host[b * per:(b + 1) * per]):
                            bad.append((name, b, sl, "fetched" if b in fetched else "hit"))
                if bad:
                    print(f"[kv slot] layer {layer} pos {int(self.steps[0, 0])}: {len(bad)} stale (first {bad[:6]}); "
                          f"misses this call {int(mp[2])}", flush=True)
            if KV_DEBUG > 1 and layer == min(self.qsa):  # per step: misses placed, slots in use, evictions so far
                mp = st["map"].cpu()
                ns = st["n_slots"]
                used = int((mp[16:16 + ns] >= 0).sum())
                placed = int(mp[2])
                ev = self._kvdbg = getattr(self, "_kvdbg", 0) + max(0, placed - getattr(self, "_kvfree", ns))
                self._kvfree = ns - used
                print(f"[kv step] pos {int(self.steps[0, 0])} width {int(self.steps[0, 3])} misses {placed} "
                      f"slots used {used}/{ns} evictions so far {ev}", flush=True)
            if KV_DEBUG:  # eager only: every selected cell's block must be resident now
                w = self.steps[:T, 3].cpu()
                for j in range(T):
                    cells = ids[j, :int(w[j])].long()
                    pages = st["table"][cells // 4]
                    bad = int((pages < 0).sum())
                    if bad or KV_DEBUG > 1:
                        print(f"[kv debug] layer {layer} pos {int(self.steps[j, 0])} width {int(w[j])}: {bad} cells "
                              f"unresident, ids min {int(cells.min())} max {int(cells.max())}, "
                              f"ascending {bool((cells[1:] >= cells[:-1]).all())}", flush=True)
        attn = torch.empty(T, c.n_head * c.head_dim, device=self.dev)
        for j in range(T):
            sj = sts[j]
            ops.qsa_decode_attn_step(qcur[j], sj["k_q"], sj["v_q"], sj["k_s"], sj["v_s"], sj["table"], ids[j],
                                     self.steps[j], self.cap, qs, self.attn_scratch, attn[j])
        if KV_DEBUG > 3:  # first-divergence hunt: hashes of this layer's input and attention output
            torch.cuda.synchronize()
            print(f"[hash] pos {int(self.steps[0, 0])} layer {layer} x {x.double().sum().item():.9e} "
                  f"q {qcur.double().sum().item():.9e} attn {attn.double().sum().item():.9e} "
                  f"ids {int(ids[0, :int(self.steps[0, 3])].long().sum())}", flush=True)
        attn32 = torch.empty_like(attn)
        ops.qsa_gate_apply(attn, q_full, attn32, c.n_head * T, c.head_dim)
        return self._mmvq(p + "attn_output.weight", attn32, c.n_head * c.head_dim, c.n_embd, T, out=out)

    def _qsa_side(self, layer: int, x: torch.Tensor, T: int, out, sts, st, p) -> torch.Tensor:
        """_qsa with the indexer chain on a side stream (VLLM_STRATA_BLOCK_SIDE, tetnic 2026-12-13)."""
        c, ops, qs = self.c, self.ops, self.qs
        nkv = c.n_head_kv * c.head_dim
        idx_raw = torch.empty(T, c.idx_dim, device=self.dev)
        q_idx = torch.empty(T, c.idx_n_head * c.idx_dim, device=self.dev)
        scores = torch.empty(T, self.max_blocks, device=self.dev)
        ids = torch.empty(T, self.cap, dtype=torch.int32, device=self.dev)
        s_ix = self._fork(0)
        with torch.cuda.stream(s_ix):   # the indexer chain
            ops.bf16_gemv(x, self.w[p + "indexer.k_proj.weight"].view(torch.bfloat16), idx_raw, c.n_embd, c.idx_dim, T)
            self.save[layer]["idx_raw"][:T].copy_(idx_raw)
            for j in range(T):
                sj = sts[j]
                ops.qsa_indexer_append(idx_raw[j], self.steps[j], 0, self.w[p + "indexer.k_norm.weight"], EPS,
                                       sj["tail"], sj["dead"], sj["pooled"], sj["block_pos"], self.max_cells, qs)
            ops.bf16_gemv(x, self.w[p + "indexer.q_proj.weight"].view(torch.bfloat16), q_idx, c.n_embd,
                          c.idx_n_head * c.idx_dim, T)
            self._norm_rope(q_idx, self.w[p + "indexer.q_norm.weight"], c.idx_n_head * T, c.idx_dim, self.pos_i)
            if self.rows is None:  # one sequence: every query scores the same pooled keys
                ops.qsa_block_scores(st["pooled"], st["dead"], q_idx, self.steps[:T], T, self.max_blocks, qs, scores)
                ops.qsa_block_topk(scores, self.steps[:T], T, self.max_blocks, self.cap, qs, ids)
            else:
                for j in range(T):
                    sj = sts[j]
                    ops.qsa_block_scores(sj["pooled"], sj["dead"], q_idx[j], self.steps[j:j + 1], 1, self.max_blocks,
                                         qs, scores[j])
                    ops.qsa_block_topk(scores[j], self.steps[j:j + 1], 1, self.max_blocks, self.cap, qs, ids[j])
        ops.quantize_q8_1(x, self.q8, c.n_embd, T)
        kcur = self._mmvq(p + "attn_k.weight", x, c.n_embd, nkv, T, quantize=False)
        vcur = self._mmvq(p + "attn_v.weight", x, c.n_embd, nkv, T, quantize=False)
        self._norm_rope(kcur, self.w[p + "attn_k_norm.weight"], c.n_head_kv * T, c.head_dim, self.pos_kv)
        streamed = self.rows is None and "host" in st
        if not streamed:
            for j in range(T):
                sj = sts[j]
                ops.kv_append_q8_step(sj["k_q"], sj["v_q"], sj["k_s"], sj["v_s"], sj["table"], self.steps[j], kcur[j],
                                      vcur[j], qs)
        q_full = self._mmvq(p + "attn_q.weight", x, c.n_embd, c.n_head * 2 * c.head_dim, T, quantize=False)
        qcur = q_full.view(T, c.n_head, 2 * c.head_dim)[:, :, :c.head_dim].contiguous().view(T, -1)
        self._norm_rope(qcur, self.w[p + "attn_q_norm.weight"], c.n_head * T, c.head_dim, self.pos_q)
        torch.cuda.current_stream().wait_stream(s_ix)
        if streamed:
            # the selected blocks into the VRAM slots, THEN the new cells (host copy + slot if resident): a block
            # copied in from the host copy right after this step's kernel wrote a cell there could miss that cell
            # (30 Oct, 3060: append-then-resolve gave KL 0.02-0.06 vs resident with every slot correct afterwards)
            ops.kv_stream_resolve_q8(st["table"], st["map"], st["n_slots"], st["k_q"], st["v_q"], st["k_s"], st["v_s"],
                                     *st["host"], ids, self.steps[:T], T, self.cap, qs)
            for j in range(T):
                ops.kv_append_q8_step_host(st["k_q"], st["v_q"], st["k_s"], st["v_s"], st["table"], self.steps[j],
                                           kcur[j], vcur[j], qs, *st["host"])
            if KV_DEBUG > 2:  # before the attention reads: every selected block's slot must equal its host block
                torch.cuda.synchronize()
                ns = st["n_slots"]
                mp = st["map"].cpu()
                fetched = set(mp[16 + 3 * ns:16 + 3 * ns + int(mp[2])].tolist())
                tab = st["table"].cpu()
                blocks = sorted(set((ids[0, :int(self.steps[0, 3])].long() // 4).tolist()))
                bad = []
                for name, dev, host in zip(("k_q", "v_q", "k_s", "v_s"), (st["k_q"], st["v_q"], st["k_s"], st["v_s"]),
                                           st["host"]):
                    per = dev.numel() // ns
                    d = dev.cpu()
                    for b in blocks:
                        sl = int(tab[b])
                        if sl >= 0 and not torch.equal(d[sl * per:(sl + 1) * per], host[b * per:(b + 1) * per]):
                            bad.append((name, b, sl, "fetched" if b in fetched else "hit"))
                if bad:
                    print(f"[kv slot] layer {layer} pos {int(self.steps[0, 0])}: {len(bad)} stale (first {bad[:6]}); "
                          f"misses this call {int(mp[2])}", flush=True)
            if KV_DEBUG > 1 and layer == min(self.qsa):  # per step: misses placed, slots in use, evictions so far
                mp = st["map"].cpu()
                ns = st["n_slots"]
                used = int((mp[16:16 + ns] >= 0).sum())
                placed = int(mp[2])
                ev = self._kvdbg = getattr(self, "_kvdbg", 0) + max(0, placed - getattr(self, "_kvfree", ns))
                self._kvfree = ns - used
                print(f"[kv step] pos {int(self.steps[0, 0])} width {int(self.steps[0, 3])} misses {placed} "
                      f"slots used {used}/{ns} evictions so far {ev}", flush=True)
            if KV_DEBUG:  # eager only: every selected cell's block must be resident now
                w = self.steps[:T, 3].cpu()
                for j in range(T):
                    cells = ids[j, :int(w[j])].long()
                    pages = st["table"][cells // 4]
                    bad = int((pages < 0).sum())
                    if bad or KV_DEBUG > 1:
                        print(f"[kv debug] layer {layer} pos {int(self.steps[j, 0])} width {int(w[j])}: {bad} cells "
                              f"unresident, ids min {int(cells.min())} max {int(cells.max())}, "
                              f"ascending {bool((cells[1:] >= cells[:-1]).all())}", flush=True)
        attn = torch.empty(T, c.n_head * c.head_dim, device=self.dev)
        for j in range(T):
            sj = sts[j]
            ops.qsa_decode_attn_step(qcur[j], sj["k_q"], sj["v_q"], sj["k_s"], sj["v_s"], sj["table"], ids[j],
                                     self.steps[j], self.cap, qs, self.attn_scratch, attn[j])
        if KV_DEBUG > 3:  # first-divergence hunt: hashes of this layer's input and attention output
            torch.cuda.synchronize()
            print(f"[hash] pos {int(self.steps[0, 0])} layer {layer} x {x.double().sum().item():.9e} "
                  f"q {qcur.double().sum().item():.9e} attn {attn.double().sum().item():.9e} "
                  f"ids {int(ids[0, :int(self.steps[0, 3])].long().sum())}", flush=True)
        attn32 = torch.empty_like(attn)
        ops.qsa_gate_apply(attn, q_full, attn32, c.n_head * T, c.head_dim)
        return self._mmvq(p + "attn_output.weight", attn32, c.n_head * c.head_dim, c.n_embd, T, out=out)

    def _router_shared(self, layer: int, x: torch.Tensor, T: int):
        """Router into self.ids / self.wts, the shared expert into self.shared, x's Q8_1 copy for the GPU experts."""
        c, ops, k = self.c, self.ops, self.c.n_expert_used
        p = f"blk.{layer}."
        names = [p + f"ffn_{r}_shexp.weight" for r in ("gate", "up", "down")]
        (gt, gw), (ut, uw), (dt, dw) = (self.w[n] for n in names)

        def shared_expert():
            q8 = torch.empty(max(ops.q8_1_bytes(c.n_embd, T), ops.q8_1_bytes(c.n_ff_shared, T)), dtype=torch.uint8,
                             device=self.dev)
            gate, up = torch.empty(T, c.n_ff_shared, device=self.dev), torch.empty(T, c.n_ff_shared, device=self.dev)
            g = torch.empty(T, device=self.dev)
            ops.shared_expert(T, x, None, gt, gw, ut, uw, dt, dw, q8, self.w[p + "ffn_gate_inp_shexp.weight"].view(
                torch.bfloat16), gate, up, g, self.shared, c.n_embd, c.n_ff_shared, None)

        if SHEXP_SIDE:
            # tetnic 2026-12-13: the shared expert beside the router + routed experts (joined in _segment)
            if self._side is None:
                self._side = torch.cuda.Stream(device=self.dev)
            self._side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._side):
                shared_expert()
            self._side_pending = True
        logits = self._bf16(p + "ffn_gate_inp.weight", x, c.n_embd, c.n_expert, T)
        ops.router_top10(logits, self.ids, self.wts, T, c.n_expert, k)
        if not SHEXP_SIDE:
            shared_expert()
        self.store.prepare(x, T)

    def _combine(self, T: int):
        """block_out = shared + the weighted routed parts (GPU rows + CPU rows, each zero where the other serves)."""
        self.ops.moe_combine(self.store.parts(T), self.wts, self.shared, self.block_out, self.c.n_embd,
                             self.c.n_expert_used, T)

    # ---------------------------------------------------------------- segments
    def _segment(self, layer: int, T: int):
        """Segment `layer` of a T-row window: the combine of layer-1, then layer up to its router and shared expert
        (layer == n_layer: the combine of the last layer and the head)."""
        c, ops, n, hc = self.c, self.ops, self.c.n_embd, self.c.hc
        if layer == 0:
            ty, table = self.w["token_embd.weight"]
            emb = torch.empty(T, n, device=self.dev)
            ops.iq_embed_rows(ty, table, self.tok_dev[:T], T, n, emb)
            self.R[:T].view(T, hc, n).copy_(emb.view(T, 1, n).expand(T, hc, n))
        else:
            self._combine(T)
        pending = layer > 0
        if layer == self.n_layer:
            ops.gr_write(self.R, self.block_out, self.inject2, self.R, n, hc, c.hc_lr, T)
            for j in range(T):
                ops.gr_read(self.R[j], self.w["output_hc_norm.weight"],
                            self.w["output_hc_down.weight"].view(torch.bfloat16),
                            self.w["output_hc_up.weight"].view(torch.bfloat16), None, EPS, n, hc, c.hc_lr, self.gr_ws,
                            self.mixed[j], None)
            if self.head_logits:  # tetnic 2026-12-13: off under vLLM (compute_logits runs the same GEMV)
                ty, w = self.w["output.weight"]
                ops.quantize_q8_1(self.mixed, self.q8, n, T)
                ops.mmvq(ty, w, self.q8, self.logits, n, c.vocab, T)
            return
        if layer in c.ple_layers:
            if pending:
                ops.gr_write(self.R, self.block_out, self.inject2, self.R, n, hc, c.hc_lr, T)
                pending = False
            p = f"blk.{layer}.ple_"
            for j in range(T):
                hist = self.rows[j].ple_hist if self.rows is not None else self.ple_hist
                ops.ple_block(self.ple_emb[j], self.R[j], hist, self.w[p + "value.weight"].view(torch.bfloat16),
                              self.w[p + "norm_key.weight"], self.w[p + "norm_query.weight"],
                              self.w[p + "norm_conv.weight"], self.w[p + "conv1d.weight"].view(torch.float16),
                              self.w[p + "key.weight"].view(torch.bfloat16), None, -1, None, self.ple_scratch,
                              self.R[j], self.ple_norm, None, None, None, None, None)
                ops.ple_history_advance(hist, self.ple_norm)
                self.ple_norm_save[j].copy_(self.ple_norm)
        wn, wd, wu, wi = self._hc(layer, "attn")
        if self.gr_fused:
            xn = self.xn if T > 1 or self.gr_xn1 else None
            ops.fused_gr_read(self.R, wn, wd, wu, wi, EPS, pending, self.block_out if pending else None,
                              self.inject2 if pending else None, self.lo, self.rs, self.inject, self.mixed, n, hc,
                              c.hc_lr, T, xn, *(self._hc_q8(layer, "attn") if xn is not None else ()))
        else:
            if pending:
                ops.gr_write(self.R, self.block_out, self.inject2, self.R, n, hc, c.hc_lr, T)
            for j in range(T):
                ops.gr_read(self.R[j], wn, wd, wu, wi, EPS, n, hc, c.hc_lr, self.gr_ws, self.mixed[j], self.inject[j])
        # tetnic 2026-12-09: x is a view (mixed is next written by the ffn read below, after the block), and the block's
        # last projection writes block_out itself: two copy kernels fewer a layer, bit-identical
        x = self.mixed[:T]
        bo = self.block_out[:T]
        k_tap = self.tap_idx.get(layer)
        if k_tap is not None:  # DFlash2 tap (tetnic 2026-12-13)
            self.taps[k_tap, :T].copy_(x)
        y = self._qsa(layer, x, T, out=bo) if c.is_attention(layer) else self._gdn(layer, x, T, out=bo)
        if y.data_ptr() != bo.data_ptr():
            bo.copy_(y)
        wn, wd, wu, wi = self._hc(layer, "ffn")
        # tetnic 2026-12-13: the ffn read writes x_ffn directly (XFFN_DIRECT; nothing reads mixed before the next
        # layer's read or the head rewrites it): one copy kernel fewer per layer on the critical path, bitwise the same
        mx = self.x_ffn if XFFN_DIRECT else self.mixed
        if self.gr_fused:
            xn = self.xn if T > 1 or self.gr_xn1 else None
            ops.fused_gr_read(self.R, wn, wd, wu, wi, EPS, True, self.block_out, self.inject, self.lo, self.rs,
                              self.inject2, mx, n, hc, c.hc_lr, T, xn,
                              *(self._hc_q8(layer, "ffn") if xn is not None else ()))
        else:
            ops.gr_write(self.R, self.block_out, self.inject, self.R, n, hc, c.hc_lr, T)
            for j in range(T):
                ops.gr_read(self.R[j], wn, wd, wu, wi, EPS, n, hc, c.hc_lr, self.gr_ws, mx[j], self.inject2[j])
        if not XFFN_DIRECT:
            self.x_ffn[:T].copy_(self.mixed[:T])
        self._router_shared(layer, self.x_ffn, T)
        if self.store.devplan:
            self.store.dispatch_dev(layer, self.ids, T)
        if self._side_pending:
            torch.cuda.current_stream().wait_stream(self._side)
            self._side_pending = False

    def _layers(self, gs, T: int):
        """The window's segments and dispatches: from C++ when they are captured graphs (VLLM_STRATA_CXX_LOOP), else
        the Python loop (also the device plan, whose dispatch is inside the segments)."""
        st = self.store
        if gs is not None and CXX_LOOP and not st.devplan:
            execs = self._execs.get(id(gs))
            if execs is None:
                execs = self._execs[id(gs)] = [g.raw_cuda_graph_exec() for g in gs]
            st.window_loop(execs, self.ids, self.x_ffn, T)
            return
        tm = self._seg_timer_begin(T) if SEG_TIMER and gs is not None else None
        for layer in range(self.n_layer + 1):
            if gs is not None:
                if tm is not None:
                    tm[layer].record()
                gs[layer].replay()
            else:
                self._segment(layer, T)
            if layer < self.n_layer:
                self._dispatch(layer, T)
        if tm is not None:
            self._seg_timer_end(tm, T)

    def _seg_timer_begin(self, T: int):
        """Events for one window: ev[l] before segment l, ev[n+1] after the last. Window rows are timed separately."""
        st = self.__dict__.setdefault("_segt", {"pend": [], "acc": {}, "prev_end": None})
        n = self.n_layer + 2
        return [torch.cuda.Event(enable_timing=True) for _ in range(n)]

    def _seg_timer_end(self, ev, T: int):
        ev[-1].record()
        st = self._segt
        st["pend"].append((T, ev, st["prev_end"]))
        st["prev_end"] = ev[-1]
        if len(st["pend"]) < 64:
            return
        ev[-1].synchronize()
        for t, e, prev in st["pend"]:
            a = st["acc"].setdefault(t, {"n": 0, "win": 0.0, "seg": [0.0] * (len(e) - 1), "gap": 0.0, "ngap": 0})
            a["n"] += 1
            a["win"] += e[0].elapsed_time(e[-1])
            for i in range(len(e) - 1):
                a["seg"][i] += e[i].elapsed_time(e[i + 1])
            if prev is not None:
                g = prev.elapsed_time(e[0])
                if g < 1000.0:  # ignore idle time between requests
                    a["gap"] += g
                    a["ngap"] += 1
                    a.setdefault("gaps", []).append(g)
        st["pend"] = []
        for t, a in sorted(st["acc"].items()):
            if a["n"] < SEG_TIMER:
                continue
            n, seg = a["n"], a["seg"]
            head = seg[-1] / n
            lay = [x / n for x in seg[:-1]]
            top = sorted(range(len(lay)), key=lambda i: -lay[i])[:5]
            print(f"[strata segtimer] T={t} windows={n}: target window GPU {a['win'] / n:.2f} ms "
                  f"(layers {sum(lay):.2f} + head {head:.2f}); between windows {a['gap'] / max(a['ngap'], 1):.2f} ms "
                  f"(median {sorted(a.get('gaps') or [0])[len(a.get('gaps') or [0]) // 2]:.3f}, "
                  f"p10 {sorted(a.get('gaps') or [0])[len(a.get('gaps') or [0]) // 10]:.3f}); "
                  f"layer mean {sum(lay) / len(lay):.3f} ms, top " + ", ".join(f"L{i} {lay[i]:.3f}" for i in top), flush=True)
            st["acc"][t] = {"n": 0, "win": 0.0, "seg": [0.0] * len(seg), "gap": 0.0, "ngap": 0}

    def _dispatch(self, layer: int, T: int):
        if not self.store.devplan:  # VLLM_STRATA_DEVPLAN: dispatched inside the segment
            self.store.dispatch(layer, self.ids, self.x_ffn, T)

    # ---------------------------------------------------------------- graphs
    def _capture(self):
        """One CUDA graph per segment per window length, sharing one memory pool: every value that crosses a segment
        lives in a fixed buffer, so a graph's pool temporaries are dead once it finishes."""
        torch.cuda.synchronize()
        pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        for T in range(1, self.MT + 1):
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.inference_mode():
                for layer in range(self.n_layer + 1):  # warm-up: lazy inits outside the capture; state reset after
                    self._segment(layer, T)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            gs = []
            with torch.inference_mode():
                for layer in range(self.n_layer + 1):
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        self._segment(layer, T)
                    gs.append(g)
            self.graphs[T] = gs
            if T > 1:
                g = torch.cuda.CUDAGraph()
                with torch.inference_mode(), torch.cuda.graph(g, pool=pool):
                    self._gdn_commit(T)
                self.commit_graphs[T] = g
        torch.cuda.synchronize()
        self.reset()

    # ---------------------------------------------------------------- windows
    def _ple_rows(self, tokens: list[int]):
        prev = list(self.ple_prev)
        for j, token in enumerate(tokens):
            rows = torch.empty(1, 16, dtype=torch.int32, device="cpu")
            self.ops.ngram_rows(torch.tensor([token], dtype=torch.int32, device="cpu"), torch.tensor([prev], dtype=torch.int32, device="cpu"),
                                rows, 1, self.c.ple_consts)
            raw = torch.from_numpy(np.ascontiguousarray(self.ple_rows[rows.view(-1).long().numpy()]))
            self.ops.ple_rows_dequant(self.ple_fmt, 1.0, raw, self.ple_emb_host[j].view(16, -1), 16, self.c.ple_dim)
            prev = [prev[1], token]
        self.ple_emb.copy_(self.ple_emb_host, non_blocking=True)

    @torch.inference_mode()
    def window(self, tokens: list[int], graph_key: tuple | None = None) -> torch.Tensor:
        """Run positions pos .. pos + T - 1 on `tokens`; logits [T, vocab] (row j predicts the token after row j).
        Follow with commit(a). graph_key: as in forward_rows, for a bound state whose tensors (block tables included)
        have fixed addresses for that key - the segments replay as graphs captured per key."""
        T = len(tokens)
        if not 1 <= T <= self.MT:
            raise ValueError(f"window of {T} rows; this runner was built for 1..{self.MT}")
        if self.T:
            raise RuntimeError("commit() the previous window first")
        self._check_own(T)
        if PROF:
            t0 = time.perf_counter()
        torch.cuda.current_stream().synchronize()  # the host input buffers may still feed the previous copies
        if T > 1:
            for dst, src in zip(self.ckpt, self._recurrent()):
                dst.copy_(src)
        c, MT = self.c, self.MT
        if CXX_INPUTS:
            if self._ple_table_t is None:
                with warnings.catch_warnings():  # the read-only map: the op only reads it
                    warnings.simplefilter("ignore")
                    self._ple_table_t = torch.from_numpy(self.ple_rows)
            self.ops.tetnic_window_inputs(list(tokens), self.pos, list(self.ple_prev), self.qs, list(self.n_pos), MT,
                                          self.in_host, self._ple_table_t, self.ple_fmt, self.ple_emb_host,
                                          self.c.ple_consts, c.ple_dim)
            self.in_dev.copy_(self.in_host, non_blocking=True)
            self.ple_emb.copy_(self.ple_emb_host, non_blocking=True)
        else:
            inp = self.in_host.numpy()
            step4 = torch.empty(4, dtype=torch.int32, device="cpu")
            for j, token in enumerate(tokens):
                pos = self.pos + j
                inp[j] = token
                self.ops.qsa_step_fill(step4, pos, self.qs)
                inp[MT + 4 * j:MT + 4 * j + 4] = step4.numpy()
            o = 5 * MT
            for nh in self.n_pos:
                inp[o:o + T * nh] = np.repeat(np.arange(self.pos, self.pos + T, dtype=np.int32), nh)
                o += MT * nh
            self.in_dev.copy_(self.in_host, non_blocking=True)
            self._ple_rows(tokens)
        self._win_key = (T, ("window",) + tuple(graph_key)) if graph_key is not None and ROW_GRAPHS > 0 else None
        gs = self.graphs[T] if self.graphs else (
            self._row_graph_set(self._win_key) if self._win_key is not None else None)
        self._layers(gs, T)
        self.store.dev_R = T * self.store.k  # routing rows the device plan wrote (read back for the heat)
        self.store.end_window()
        self.T = T
        self._tokens = list(tokens)
        if PROF:
            torch.cuda.synchronize()
            self.prof["step"] += time.perf_counter() - t0
            self.prof["steps"] += 1
        return self.logits[:T]

    # tetnic 2026-12-09, MTP for more than one request: a verify window stays open until sampling says how many rows
    # were accepted, and the window's commit inputs live in shared buffers. stash_window(key) parks them per request
    # (one fused copy) and closes the window; restore_window(key) brings them back right before that request's commit.
    def _win_tensors(self) -> list[torch.Tensor]:
        ts = [t for sv in self.save.values() for t in sv.values()]
        ts += [self.ple_norm_save, self.in_dev]
        if self.T > 1 and self.ckpt is not None:
            ts += list(self.ckpt)
        return ts

    def stash_window(self, key):
        ts = self._win_tensors()
        st = self.__dict__.setdefault("_win_stash", {})
        ent = st.get(key)
        bufs = ent[0] if ent is not None and len(ent[0]) == len(ts) else [torch.empty_like(t) for t in ts]
        torch._foreach_copy_(bufs, ts)
        st[key] = (bufs, self.T, self._tokens, self._win_key)
        self.T = 0

    def restore_window(self, key) -> bool:
        st = self.__dict__.get("_win_stash", {})
        ent = st.get(key)
        if ent is None or self.T or ent[1] == 0:
            return False
        st[key] = (ent[0], 0, None, None)  # consumed (buffers kept for reuse)
        bufs, T, tokens, win_key = ent
        self.T, self._tokens, self._win_key = T, tokens, win_key
        torch._foreach_copy_(self._win_tensors(), bufs)
        return True

    @torch.inference_mode()
    def commit(self, a: int):
        """Keep the window's first a rows (1 <= a <= T): restore the recurrent state and replay those rows' updates
        when a < T."""
        T = self.T
        if not 1 <= a <= T:
            raise ValueError(f"commit({a}) of a {T}-row window")
        if T > 1:
            self.n_keep_host[0] = a
            self.n_keep.copy_(self.n_keep_host, non_blocking=True)
            if self.graphs:
                self.commit_graphs[T].replay()
            elif self._win_key in self.row_commit:  # the verify window's slot set: its captured commit
                self.row_commit[self._win_key].replay()
            else:
                self._gdn_commit(T)
            if a < T:
                self._rollback(a)
            torch.cuda.current_stream().synchronize()  # n_keep_host is reused by the next commit
        for token in self._tokens[:a]:
            self.ple_prev = [self.ple_prev[1], token]
        self.pos += a
        self.T = 0

    def _rollback(self, a: int):
        """The indexer and PLE state back to before the window, then the first a rows' updates again."""
        ops = self.ops
        for dst, src in zip(self._recurrent(), self.ckpt):
            dst.copy_(src)
        for j in range(a):
            ops.ple_history_advance(self.ple_hist, self.ple_norm_save[j])
        for layer, st in self.qsa.items():
            sv = self.save[layer]
            for j in range(a):
                ops.qsa_indexer_append(sv["idx_raw"][j], self.steps[j], 0, self.w[f"blk.{layer}.indexer.k_norm.weight"],
                                       EPS, st["tail"], st["dead"], st["pooled"], st["block_pos"], self.max_cells,
                                       self.qs)

    rows_out = None  # set by the vLLM model while a prompt needs every row's head input (prompt logprobs)

    def head_rows(self, R: torch.Tensor, n: int, out: torch.Tensor):
        """The head's input (output_hc mix) for final residual rows R[:n] into out[:n] (float32 [n, n_embd]): what
        _head computes for the last row, for every row (prompt logprobs score each prompt position)."""
        c = self.c
        wn, wd, wu = (self.w["output_hc_norm.weight"], self.w["output_hc_down.weight"].view(torch.bfloat16),
                      self.w["output_hc_up.weight"].view(torch.bfloat16))
        for j in range(n):
            self.ops.gr_read(R[j], wn, wd, wu, None, EPS, c.n_embd, c.hc, c.hc_lr, self.gr_ws, out[j], None)

    def prefill(self, tokens: list[int], chunk: int | None = None, on_rows=None) -> torch.Tensor:
        """Read prompt tokens through the chunked prompt path (STRATA-INTEGRATION P0): the state a run of 1-row steps
        leaves, the logits after the last token, and the final residual rows of the last chunk in
        self.prefiller.R_last (the MTP layer's prompt input). on_rows(R, i0, n): called after each window / chunk with
        its final residual rows R[:n] (positions pos + i0 ..), e.g. to feed an MTP drafter."""
        from .prefill import (CHUNK, EVEN, MIN_TOKENS, STREAM, STREAM_MAX_MIB, STREAM_MIB, STREAM_MIN,  # noqa: PLC0415
                              TOKEN_BYTES, TOKEN_PEAK, FlashNextPrefill, stream_bytes)

        if self.T:
            raise RuntimeError("commit() the window first")
        self._check_own(len(tokens))
        if len(tokens) < MIN_TOKENS:  # short: the decode windows are faster than staging the experts
            logits = None
            for i in range(0, len(tokens), self.MT):
                n = len(tokens[i:i + self.MT])
                logits = self.window(tokens[i:i + self.MT])[-1]
                self.last_mixed = self.mixed[n - 1].clone()  # the head's input for the last token
                self.commit(n)
                if self.tap_out is not None:  # DFlash2: this window's taps -> the prompt rows
                    self.tap_out[:, self.tap_base + i:self.tap_base + i + n].copy_(self.taps[:, :n])
                if on_rows is not None:
                    on_rows(self.R, i, n)
                if self.rows_out is not None:
                    self.rows_out(self.R, i, n)
            return logits
        if getattr(self, "prefiller", None) is None:
            self.prefiller = FlashNextPrefill(self)
        chunk = min(chunk or CHUNK, len(tokens))
        if EVEN:  # equal chunks: no small tail chunk that streams every expert for a few tokens
            chunk = -(-len(tokens) // -(-len(tokens) // chunk))
        # the chunk buffers borrow expert-cache segments when the free VRAM (with PyTorch's cached blocks) is short
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        lend_stage = getattr(self, "stage_lend", False) and getattr(self.prefiller, "stage", None) is None and any(
            "host" in st for st in self.qsa.values())
        streaming = STREAM and chunk >= STREAM_MIN  # the continuous expert stream's ring, lent like the chunk buffers
        deficit = (chunk * TOKEN_BYTES + (self.stage_bytes if lend_stage else 0)
                   + (stream_bytes(self.store) if streaming else 0) + (256 << 20) - free)
        lent0 = self.store.lent
        if deficit > 0:
            self.store.lend(-(-deficit // self.store.segment_bytes()))
        ring_mib = 0
        # auto ring: free memory after the loan minus the LEARNED peak of the prompt path (per chunk token, the highest
        # measured so far on this server; 11-02: 453 KB at chunk 4496, a guessed 430 KB went OOM at 250k) and a
        # margin. The first streamed call has no measurement and uses the staging ring. Once chosen, the ring keeps
        # one size for the life of the server (a size that changed every call fragmented the allocator), shrinking
        # only when a later call measures a higher peak.
        per_tok = getattr(self, "_pf_peak_per_tok", 0.0)
        if streaming and STREAM_MIB < 0 and per_tok > 0:
            avail = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                     - int(chunk * per_tok * 1.05) - (384 << 20))
            want = min(avail, STREAM_MAX_MIB << 20) // (64 << 20) * (64 << 20)
            fixed = getattr(self, "_ring_fixed", None)
            if fixed is not None and want >= fixed:
                want = fixed
            if want >= 1.25 * self.prefiller.ring.numel():
                try:
                    self.prefiller.stream_buf = torch.empty(int(want), dtype=torch.uint8, device=self.dev)
                    ring_mib = int(want) >> 20
                    self._ring_fixed = int(want)
                except torch.OutOfMemoryError:
                    self.prefiller.stream_buf = None
        memlog = os.environ.get("VLLM_STRATA_PREFILL_MEMLOG") == "1"
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()  # the prompt path peak, measured every call (ring excluded)
        alloc0 = torch.cuda.memory_allocated()
        if memlog:  # where the prompt path VRAM goes (sizing the expert stream ring)
            mi = torch.cuda.mem_get_info()
            kind = "auto" if ring_mib else "staging ring"
            print(f"[strata prefill mem] tokens {len(tokens)} chunk {chunk}: free before {free / 2**20:.0f} MiB, deficit "
                  f"{deficit / 2**20:.0f} MiB, lent {lent0} -> {self.store.lent} of {len(self.store.segs)} segments "
                  f"({self.store.segment_bytes() / 2**20:.0f} MiB each); now device free {mi[0] / 2**20:.0f} MiB, "
                  f"allocated {torch.cuda.memory_allocated() / 2**20:.0f}, reserved {torch.cuda.memory_reserved() / 2**20:.0f}; "
                  f"stream ring {ring_mib or self.prefiller.ring.numel() >> 20} MiB ({kind}); "
                  f"learned peak {per_tok / 1000:.0f} KB/token", flush=True)
        try:
            logits = None
            for i in range(0, len(tokens), chunk):
                self.prefiller.tap_row = self.tap_base + i  # DFlash2: where this chunk's tap rows go
                logits = self.prefiller.chunk(tokens[i:i + chunk])
                if on_rows is not None:
                    on_rows(self.prefiller.R_last, i, len(tokens[i:i + chunk]))
                if self.rows_out is not None:
                    self.rows_out(self.prefiller.R_last, i, len(tokens[i:i + chunk]))
            logits = logits.clone()
            self.last_mixed = self.mixed[0].clone()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - alloc0
            if chunk >= STREAM_MIN:  # learn the prompt path peak per chunk token (the auto ring sizes from it)
                self._pf_peak_per_tok = max(getattr(self, "_pf_peak_per_tok", 0.0), peak / chunk)
            if memlog:
                print(f"[strata prefill mem] peak over the prompt: +{(torch.cuda.max_memory_allocated() - alloc0) / 2**20:.0f} "
                      f"MiB allocated ({(torch.cuda.max_memory_allocated() - alloc0) / max(1, chunk) / 1000:.0f} KB per chunk "
                      f"token vs TOKEN_BYTES {TOKEN_BYTES // 1000} KB), device free now {torch.cuda.mem_get_info()[0] / 2**20:.0f} MiB",
                      flush=True)
        finally:
            self.kv_evict()
            self.prefiller.R_last = None
            if lend_stage:
                self.prefiller.stage = None  # back to the caching allocator, then to the expert segments
            self.prefiller.release_stream()
            self.store.restore()
        return logits

    def new_row_state(self) -> RowState:
        """Fresh zeroed state for one more request (what a vLLM cache slot holds), shaped as the runner's own."""
        c, d = self.c, self.dev
        f = lambda *s: torch.zeros(*s, device=d)  # noqa: E731
        gdn = {layer: {k: torch.zeros_like(t) for k, t in st.items()} for layer, st in self.gdn.items()}
        qsa = {}
        for layer, st in self.qsa.items():
            qsa[layer] = {k: (t if k == "table" else torch.zeros_like(t)) for k, t in st.items()}
        return RowState(gdn=gdn, qsa=qsa, ple_hist=f(9 * c.hc * c.n_embd))

    @torch.inference_mode()
    def forward_rows(self, tokens: list[int], positions: list[int], rows: list[RowState],
                     graph_key: tuple | None = None) -> torch.Tensor:
        """One decode row per request (len <= max_t), each on its own state: logits [T, vocab]. No commit: each row's
        state advances by its one token. graph_key: identifies the rows' state tensors (e.g. their cache slots) when
        every tensor a row reads lives at a fixed address for that key (block tables included: copy them into fixed
        buffers); the segments are then captured once per key, on its second sighting, and replayed (ROW_GRAPHS
        caps the kept sets). None: eager."""
        T = len(tokens)
        if not 1 <= T <= self.MT or len(rows) != T or len(positions) != T:
            raise ValueError(f"forward_rows takes 1..{self.MT} rows with a position and a state each")
        torch.cuda.current_stream().synchronize()
        MT, inp = self.MT, self.in_host.numpy()
        step4 = torch.empty(4, dtype=torch.int32, device="cpu")
        for j, (token, pos) in enumerate(zip(tokens, positions)):
            inp[j] = token
            self.ops.qsa_step_fill(step4, pos, self.qs)
            inp[MT + 4 * j:MT + 4 * j + 4] = step4.numpy()
        o = 5 * MT
        for nh in self.n_pos:
            inp[o:o + T * nh] = np.repeat(np.asarray(positions, dtype=np.int32), nh)
            o += MT * nh
        self.in_dev.copy_(self.in_host, non_blocking=True)
        for j, (token, row) in enumerate(zip(tokens, rows)):
            self._ple_row(j, token, row.ple_prev)
        self.ple_emb.copy_(self.ple_emb_host, non_blocking=True)
        self.rows = rows
        try:
            gs = self._row_graph_set((T, graph_key)) if graph_key is not None and ROW_GRAPHS > 0 else None
            self._layers(gs, T)
        finally:
            self.rows = None
        self.store.dev_R = T * self.store.k  # routing rows the device plan wrote (read back for the heat)
        self.store.end_window()
        return self.logits[:T]

    def _row_graph_set(self, k):
        """The segment graphs of rows-mode key k (T, slots), captured on k's second sighting (the first ran eagerly,
        so lazy initialisations are done; capturing records without running, so the state is untouched)."""
        gs = self.row_graphs.get(k)
        if gs is not None:
            self.row_graphs.move_to_end(k)
            return gs
        n = self.row_seen.get(k, 0) + 1
        self.row_seen[k] = n
        if n < 2:
            return None
        if self.row_pool is None:
            self.row_pool = torch.cuda.graph_pool_handle()
        if getattr(self, "row_graphs_full", False):
            return None
        T = k[0]
        torch.cuda.current_stream().synchronize()
        gs = []
        try:
            for layer in range(self.n_layer + 1):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.row_pool):
                    self._segment(layer, T)
                gs.append(g)
            if T > 1:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.row_pool):
                    self._gdn_commit(T)
                self.row_commit[k] = g
        except (torch.OutOfMemoryError, RuntimeError) as e:  # no VRAM left for another graph set: stay eager
            gs.clear()  # free the partial graph set (was `del gs`: same effect, but linters then flag gs below)
            torch.cuda.synchronize()
            self.row_graphs_full = True
            print(f"[strata runner] row graph capture failed ({type(e).__name__}: {str(e)[:80]}); keeping "
                  f"{len(self.row_graphs)} graph sets, new keys run eagerly", flush=True)
            return None
        self.row_graphs[k] = gs
        self.row_seen.pop(k, None)
        while len(self.row_graphs) > ROW_GRAPHS:
            self.row_commit.pop(self.row_graphs.popitem(last=False)[0], None)
        return gs

    def _ple_row(self, j: int, token: int, prev):
        rows = torch.empty(1, 16, dtype=torch.int32, device="cpu")
        self.ops.ngram_rows(torch.tensor([token], dtype=torch.int32, device="cpu"), torch.tensor([list(prev)], dtype=torch.int32, device="cpu"),
                            rows, 1, self.c.ple_consts)
        raw = torch.from_numpy(np.ascontiguousarray(self.ple_rows[rows.view(-1).long().numpy()]))
        self.ops.ple_rows_dequant(self.ple_fmt, 1.0, raw, self.ple_emb_host[j].view(16, -1), 16, self.c.ple_dim)

    def _check_own(self, n: int):
        if self.qsa is self._own_qsa and self.pos + n > self.own_cells:
            raise RuntimeError(f"the runner's own state holds {self.own_cells} cells (own_cells); position {self.pos} + "
                               f"{n} tokens needs a bound request state")

    @contextlib.contextmanager
    def bound(self, row: RowState, pos: int):
        """Point the one-sequence state (what prefill() and window() read) at a request's state and position."""
        saved = (self.gdn, self.qsa, self.ple_hist, self.pos, self.ple_prev)
        self.gdn, self.qsa, self.ple_hist, self.pos, self.ple_prev = row.gdn, row.qsa, row.ple_hist, pos, list(row.ple_prev)
        try:
            yield self
        finally:
            self.gdn, self.qsa, self.ple_hist, self.pos, self.ple_prev = saved

    def step(self, token: int) -> torch.Tensor:
        """One position (a 1-row window, committed): logits [vocab]."""
        logits = self.window([token])[0]
        self.commit(1)
        return logits

    def prof_report(self) -> str:
        p, n = self.prof, max(self.prof["steps"], 1)
        sp = self.store.prof
        rest = p["step"] - sp["sync"] - sp["dispatch"]
        return (f"per window {p['step'] / n * 1e3:.1f} ms: waiting on GPU at the router sync {sp['sync'] / n * 1e3:.1f}, "
                f"expert dispatch (plan + CPU pool) {sp['dispatch'] / n * 1e3:.1f}, host launch/Python {rest / n * 1e3:.1f}")

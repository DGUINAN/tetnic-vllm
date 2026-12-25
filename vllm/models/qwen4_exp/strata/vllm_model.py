# SPDX-License-Identifier: Apache-2.0
"""Flash-Next (Qwen3.8, qwen4_exp) GGUF on the vendored Strata kernels as a vLLM model (STRATA-INTEGRATION P1).

The compute is FlashNextRunner's (rows mode for decode rows, the chunked prompt path for prefill chunks); vLLM owns
the scheduling and the per-request state, which this class declares as vLLM caches:

  * QSA K/V (12 layers): one INT8 cache layer per QSA layer declared with 2 * kv heads and no V (head_size_v=0), so
    a vLLM block [2 * kv heads, token, dim] is a K half-page (the first kv heads) then a V half-page. Strata's kernels take one page table for K and V: they see the layer as a pool of half-pages, the
    table is 2 * vLLM's block ids (the K half) and the V pool is the same pool shifted by one half-page (the
    page-id rebasing minimax_m3 uses). The FP16 scales (one per 64 values) follow the same half-page indexing. Each
    layer has its own KV cache group, hence its own block table.
  * GDN conv history + SSM state (36 layers), the QSA indexer state (12) and the PLE history (layer 1): mamba slots
    (the GDN metadata builder hands out the slot of each request).
Run: model = the HF config dir of Qwen/Qwen3.8-Flash-Next, `--hf-overrides '{"architectures":
["Qwen4ExpStrataForCausalLM"]}' --load-format dummy`, VLLM_STRATA_GGUF = the IQ2_XS GGUF (part 1), enforce_eager,
no prefix caching (P2). Greedy parity with FlashNextRunner is the gate.
"""

from __future__ import annotations

import contextlib
import functools
import time
import os
from collections.abc import Iterable
from typing import ClassVar

import numpy as np
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid, SupportsEagle3, SupportsMRoPE
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionMetadataBuilder
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, KVCacheSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from .runner import FlashNextRunner, RowState

GGUF = os.environ.get("VLLM_STRATA_GGUF", "")
# VRAM experts: the store keeps this much VRAM free for vLLM's caches, activations and the prompt path (MiB).
HEADROOM = int(os.environ.get("VLLM_STRATA_VRAM_HEADROOM_MIB", "2600"))
# tetnic: the runner's own one-sequence state is never used here (every request's state is bound from vLLM's cache);
# its K/V pages shrink to this many cells, the rest goes to the expert cache.
OWN_CELLS = int(os.environ.get("VLLM_STRATA_OWN_CELLS", "256"))
# VLLM_STRATA_STEP_TIMING=1: per-64 decode-step split of the forward (rows kernels vs host prep) and the gap to the
# next forward (vLLM's share), printed
STEP_TIMING = os.environ.get("VLLM_STRATA_STEP_TIMING", "0") == "1"
MAX_ROWS = int(os.environ.get("VLLM_STRATA_MAX_ROWS", "8"))  # decode rows per forward_rows call (<= 8)
# KV host tier (2026-11-01, STRATA-INTEGRATION / FLASHNEXT-LONGCTX step 2): > 0 = QSA K/V cells per layer kept in
# VRAM; every layer's K/V lives in pinned host RAM (max_model_len cells) and kv_stream_resolve makes the blocks a step
# selects resident (Strata's kv-resident). One seat (max_num_seqs 1). vLLM keeps only a one-block sliding window per
# QSA layer (allocated, unused), so max_model_len no longer has to fit in VRAM. Prefix caching must be off here (the
# RAM conversation cache is step 4). 0 = the K/V in vLLM's KV pool, as before.
KV_HOST_RESIDENT = int(os.environ.get("VLLM_STRATA_KV_HOST_RESIDENT", "0"))
# MTP through vLLM (one request at a time, Strata's shape): with VLLM_STRATA_MTP=1 the model loads Strata's MTP layer
# (VLLM_STRATA_MTP_RT, runtime form) and the v2 worker's StrataMTPSpeculator (vllm/v1/worker/gpu/spec_decode/
# strata_mtp) asks strata_propose() for drafts. Serve with speculative method ngram_gpu (the speculator replaces it)
# and --gdn-recover-state (one state slot per request; the model commits verify windows itself).
MTP = os.environ.get("VLLM_STRATA_MTP", "0") == "1"
MTP_RT = os.environ.get("VLLM_STRATA_MTP_RT", "/opt/Strata-data/mtp/rt")
# a draft chain stops at the first draft whose draft-head probability is below this (Strata's --spec-min-p); the
# unused draft slots are -1: the model verifies only the real rows and vLLM's rejection stops at the -1
MTP_SOLO = os.environ.get("VLLM_STRATA_MTP_SOLO", "1") == "1"
MTP_MIN_P = float(os.environ.get("VLLM_STRATA_MTP_MIN_P", "0.5"))
# tetnic 2026-12-09: the same cut for a chain's FIRST draft (0 = always propose it, the original behaviour). A draft
# pays when p x (a step's time) > the extra verify row's time: Qwen4-35B-A3B on a V100, 12.5 ms vs ~4.8 ms -> ~0.4.
MTP_MIN_P_FIRST = float(os.environ.get("VLLM_STRATA_MTP_MIN_P_FIRST", "0"))
ACTIVE: list = []  # the loaded model (the speculator runs in the same worker process)


LAZY_ROWS = os.environ.get("VLLM_STRATA_LAZY_ROWS", "1") == "1"
# tetnic 2026-12-13 (drafted by Fable, checked 10240 steps 0 mismatches): on decode-only steps take query_start_loc, the positions and the state slots from host
# mirrors instead of blocking device->host reads (each waits for the previous step's GPU work with the GPU then idle).
# Any step the mirrors cannot vouch for (spec decodes, prefill chunks, a request's first decode step, a gap in the
# positions) takes the device reads, exactly as before. On by default (=0: off). _CHECK=1: read both, report differences,
# use the device values.
MIRRORS = os.environ.get("VLLM_STRATA_MIRRORS", "1") == "1"
MIRRORS_CHECK = os.environ.get("VLLM_STRATA_MIRRORS_CHECK", "0") == "1"


class _LazyRowState(RowState):
    """A RowState whose per-layer views are built on first use (tetnic 2026-12-13). ple_prev is known at once;
    table_row(layer) gives the step's block-table row without building the rest."""

    def __init__(self, build, ple_prev, table_row):  # noqa: D107 - not the dataclass __init__ on purpose
        self.__dict__["_build"] = build
        self.__dict__["_table_row"] = table_row
        self.__dict__["ple_prev"] = ple_prev

    @property
    def built(self) -> bool:
        return "qsa" in self.__dict__

    def table_row(self, layer):
        return self._table_row(layer)

    def __getattr__(self, name):
        if name in ("gdn", "qsa", "ple_hist"):
            full = self.__dict__["_build"]()
            self.__dict__.update(gdn=full.gdn, qsa=full.qsa, ple_hist=full.ple_hist)
            return self.__dict__[name]
        raise AttributeError(name)

def _request_slots(md_l, n_req: int) -> list[int]:
    """Each request's state slot in a mamba-type group, decodes that speculate included (their single slot under
    --gdn-recover-state is column 0 of spec_state_indices)."""
    ns = md_l.non_spec_state_indices_tensor
    spec = md_l.spec_state_indices_tensor
    n_spec = md_l.num_spec_decodes or 0
    if spec is None or n_spec == 0:
        return ns[:n_req].cpu().tolist()
    sp = spec[:n_spec, 0].cpu().tolist()
    nl = ns.cpu().tolist() if ns is not None else []
    mask = md_l.spec_sequence_masks_cpu
    mask = mask.tolist() if mask is not None else [q < n_spec for q in range(n_req)]
    out, i, j = [], 0, 0
    for q in range(n_req):
        if mask[q]:
            out.append(sp[i])
            i += 1
        else:
            out.append(nl[j])
            j += 1
    return out


@contextlib.contextmanager
def _f32_default():
    """vLLM sets the default dtype to the model's (BF16); the Strata paths keep their state and scratch in FP32."""
    saved = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(saved)


def _in_f32(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _f32_default():
            return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------- caches
class StrataQSABackend(FlashAttentionBackend):
    """Paged INT8 K/V in Strata's page layout; FlashAttention's metadata (block tables, seq lens); Strata computes."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16, torch.float32]
    supported_kv_cache_dtypes: ClassVar[list] = ["auto", "int8"]

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype) -> bool:
        return True

    @classmethod
    def supports_combination(cls, *args, **kwargs) -> str | None:
        return None

    @staticmethod
    def get_name() -> str:
        return "STRATA_QSA"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [16]

    @staticmethod
    def get_builder_cls():
        return FlashAttentionMetadataBuilder

    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.LBHNC,)

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False

    @classmethod
    def customize_spec(cls, spec):
        """The page our layers really have (INT8 K and V codes), so vLLM's hybrid sizing makes the attention page
        equal to the mamba page; with BF16 assumed the pages did not match and attention blocks overlapped mamba
        slots in the shared buffer."""
        kw = dict(block_size=spec.block_size, num_kv_heads=2 * spec.num_kv_heads, head_size=spec.head_size,
                  head_size_v=0, dtype=torch.int8)
        return AttentionSpec(**kw)


class _NoImpl:
    """vLLM reads a few attributes of a layer's impl (head counts, sizes, flags); Strata computes in the model."""
    supports_dcp = False
    supports_pcp = False
    can_return_lse_for_decode = False
    need_to_return_lse_for_decode = False
    sliding_window = None
    logits_soft_cap = None
    alibi_slopes = None
    sinks = None
    kv_sharing_target_layer_name = None
    kv_cache_dtype = "int8"
    attn_type = "decoder"

    def __init__(self, num_heads: int, num_kv_heads: int, head_size: int):
        self.num_heads, self.num_kv_heads, self.head_size = num_heads, num_kv_heads, head_size
        self.scale = head_size ** -0.5


class StrataQSACache(nn.Module, AttentionLayerBase):
    supports_dcp = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str, n_heads: int, n_kv: int, head_dim: int):
        super().__init__()
        self.prefix, self.n_kv, self.head_dim = prefix, n_kv, head_dim
        self.num_heads, self.num_kv_heads, self.head_size = n_heads, n_kv, head_dim
        self.block_size = vllm_config.cache_config.block_size
        self.kv_cache = torch.tensor([])
        self.k_q = self.v_q = self.k_s = self.v_s = None
        self.impl = _NoImpl(n_heads, n_kv, head_dim)
        ctx = vllm_config.compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        ctx[prefix] = self

    def get_attn_backend(self):
        return StrataQSABackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # the block size is read here: vLLM's hybrid alignment changes it after the layers are built
        self.block_size = vllm_config.cache_config.block_size
        # n_kv heads here: vLLM applies the backend's customize_spec (2 * kv heads, no V) to this spec too
        if KV_HOST_RESIDENT:  # the K/V lives in host RAM (the model's own pools): vLLM keeps one block per request
            return AttentionSpec(block_size=self.block_size, num_kv_heads=self.n_kv, head_size=self.head_dim,
                                 head_size_v=0, dtype=torch.int8)
        return AttentionSpec(block_size=self.block_size, num_kv_heads=self.n_kv, head_size=self.head_dim,
                             head_size_v=0, dtype=torch.int8)

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # upstream 12-20 made this the abstract entry point (AttentionLayerBase); the QSA layer is plain full
        # attention to vLLM's block manager, so its spec goes to the full-attention manager as before
        return FullAttentionManager.layer_config(self.get_kv_cache_spec(vllm_config))

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """kv_cache: [kernel blocks, 2 * kv heads, block size, head_dim] int8, contiguous per block (LBHNC). Builds
        the half-page pools Strata's kernels index with 2 * block id: K = the first kv heads of a block, V the rest."""
        self.kv_cache = kv_cache
        n_blocks, h2, bs, hd = kv_cache.shape
        kvh = h2 // 2
        half = kvh * bs * hd
        if h2 != 2 * self.n_kv or kv_cache.stride() != (2 * half, bs * hd, hd, 1):
            raise ValueError(f"QSA cache {self.prefix}: expected [blocks, 2 * kv heads, block, dim] contiguous per "
                             f"block, got shape {tuple(kv_cache.shape)} stride {kv_cache.stride()}")
        self.page = bs
        self.k_q = kv_cache.as_strided((2 * n_blocks - 1, kvh, bs, hd), (half, bs * hd, hd, 1))
        self.v_q = kv_cache.as_strided((2 * n_blocks - 1, kvh, bs, hd), (half, bs * hd, hd, 1),
                                       kv_cache.storage_offset() + half)
        sp = half // 64  # scales per half-page
        scales = torch.zeros(2 * n_blocks * sp, dtype=torch.float16, device=kv_cache.device)
        self.k_s, self.v_s = scales, scales[sp:]


class _StrataState(nn.Module, MambaBase):
    """A mamba slot per request holding raw Strata state (shapes = the storage, dtypes FP32)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str, shapes: tuple, mamba_type):
        super().__init__()
        self.prefix, self._shapes, self._type = prefix, shapes, mamba_type
        self.kv_cache = (torch.tensor([]),)
        ctx = vllm_config.compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        ctx[prefix] = self

    def get_state_shape(self):
        return self._shapes

    def get_state_dtype(self):
        return tuple(torch.float32 for _ in self._shapes)

    @property
    def mamba_type(self):
        return self._type

    def forward(self):  # state only
        return None


# ---------------------------------------------------------------- the model

class _GgufEmbedding(nn.Module):
    """A drafter's input embedding read straight from the GGUF token_embd with the target's kernel (iq_embed_rows,
    on the current stream, so a drafter CUDA graph can capture it). No dense copy of the vocabulary table."""

    def __init__(self, runner, dtype: torch.dtype):
        super().__init__()
        self._r = runner
        self.out_dtype = dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        r = self._r
        ty, table = r.w["token_embd.weight"]
        n = r.c.n_embd
        ids = input_ids.reshape(-1).to(torch.int32)
        out = torch.empty(ids.numel(), n, device=ids.device)
        r.ops.iq_embed_rows(ty, table, ids, ids.numel(), n, out)
        return out.to(self.out_dtype).view(*input_ids.shape, n)

class Qwen4ExpStrataForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsMRoPE, SupportsEagle3):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if not GGUF:
            raise ValueError("set VLLM_STRATA_GGUF to the Flash-Next GGUF (part 1)")
        self.vllm_config = vllm_config
        mc = vllm_config.model_config
        max_len = mc.max_model_len
        with _f32_default():
            self.r = r = FlashNextRunner(GGUF, max_cells=max_len, max_t=MAX_ROWS, vram_headroom_mib=HEADROOM,
                                         own_cells=OWN_CELLS)
            # tetnic 2026-12-13: compute_logits runs the vocab GEMV on the rows forward() returns; the runner's own copy
            # in the head segment was a second, unused one per window (VLLM_STRATA_HEAD_TWICE=1 keeps it)
            r.head_logits = os.environ.get("VLLM_STRATA_HEAD_TWICE", "0") == "1"
            print(f"[strata glue] async_scheduling={getattr(getattr(getattr(self, 'vllm_config', None), 'scheduler_config', None), 'async_scheduling', None)}", flush=True)
            # the prompt path now, not on the first long prompt: its staging ring then counts in vLLM's memory
            # profile instead of failing once the KV cache has taken the rest
            from .prefill import FlashNextPrefill  # noqa: PLC0415

            r.prefiller = FlashNextPrefill(r)
        c = self.c = r.c
        bs = vllm_config.cache_config.block_size
        if bs % 4:
            raise ValueError("Strata's QSA needs a block size that is a multiple of its 4-cell indexer block")
        self.qs = list(r.qs)
        self.qs_own = list(r.qs)  # the runner's own shapes: the MTP drafter's K/V pool uses its page size (4)
        self.qs[8] = bs  # Strata's K/V page = vLLM's block
        self.kvs = {}  # KV host tier: QSA layer -> the seat's streamed pools
        n_blocks_idx = r.max_blocks
        self.gdn, self.idx, self.qsa = {}, {}, {}
        for layer in range(c.n_layer):
            if c.is_attention(layer):
                self.qsa[layer] = StrataQSACache(vllm_config=vllm_config, prefix=f"model.layers.{layer}.self_attn.attn",
                                                 n_heads=c.n_head, n_kv=c.n_head_kv, head_dim=c.head_dim)
                shapes = self._idx_shapes(vllm_config)
                assert KV_HOST_RESIDENT or shapes[2][0] == n_blocks_idx, "indexer pooled rows: runner and vLLM disagree"
                self.idx[layer] = _StrataState(vllm_config=vllm_config, prefix=f"model.layers.{layer}.self_attn.indexer",
                                               shapes=shapes, mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
            else:
                shapes = ((r.C, c.ssm_conv_kernel - 1), (c.ssm_heads, c.ssm_state, c.ssm_state))
                self.gdn[layer] = _StrataState(vllm_config=vllm_config, prefix=f"model.layers.{layer}.linear_attn",
                                               shapes=shapes, mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
        # the PLE history rides in the indexer states (their 5th tensor; the first indexer layer's copy is the one
        # used): a lone PLE state layer would make vLLM's hybrid group size 1 (the smallest layer-type count), i.e.
        # one KV cache group and one metadata build per layer every step (61 groups instead of 5)
        self.ple_layer = self.idx[next(iter(self.idx))]
        if KV_HOST_RESIDENT:
            if vllm_config.scheduler_config.max_num_seqs != 1:
                raise ValueError("VLLM_STRATA_KV_HOST_RESIDENT: one seat only (serve with --max-num-seqs 1)")
            if vllm_config.cache_config.enable_prefix_caching:
                raise ValueError("VLLM_STRATA_KV_HOST_RESIDENT: serve with --no-enable-prefix-caching (vLLM cannot see "
                                 "the K/V in host RAM; the conversation cache is step 4)")
            self.qs[8] = 4  # the streamed pools use Strata's own 4-cell page
            m0 = torch.cuda.memory_allocated()
            self.kvs = {layer: r.stream_pools(max_len, KV_HOST_RESIDENT) for layer in self.qsa}
            for st in self.kvs.values():  # the seat's pooled indexer keys (block scoring reads max_blocks rows)
                st["pooled"] = torch.zeros(r.max_blocks, c.idx_dim, dtype=torch.float32, device=r.dev)
            st0 = next(iter(self.kvs.values()))
            n_pages = st0["table"].numel()
            # the prompt path's staging pool (identity layout, one layer at a time, every page of the context).
            # VLLM_STRATA_KV_STAGE_LEND=1 (default; Strata's take_stage): it is allocated per prompt from the expert
            # segments the prompt path borrows and freed before they return, so decode keeps that VRAM for experts.
            # 0: allocated once here (the 11-01 step-2 layout; at 262k it costs ~0.75 GiB of expert slots).
            r.stage_bytes = 2 * st0["host"][0].numel() + 2 * 2 * (st0["host"][0].numel() // 64)
            r.stage_lend = os.environ.get("VLLM_STRATA_KV_STAGE_LEND", "1") == "1"
            if not r.stage_lend:
                pf = r.prefiller
                kq = torch.empty(st0["host"][0].numel(), dtype=torch.int8, device=r.dev)
                pf.stage = {"k_q": kq, "v_q": torch.empty_like(kq),
                            "k_s": torch.empty(kq.numel() // 64, dtype=torch.float16, device=r.dev),
                            "v_s": torch.empty(kq.numel() // 64, dtype=torch.float16, device=r.dev),
                            "table": torch.arange(n_pages, dtype=torch.int32, device=r.dev)}
            host = sum(t.numel() * t.element_size() for st in self.kvs.values() for t in st["host"])
            print(f"[strata server] KV host tier: {len(self.kvs)} QSA layers x {max_len} cells in host RAM "
                  f"({host / 2**30:.2f} GiB pinned), {KV_HOST_RESIDENT} cells per layer resident "
                  f"({st0['n_slots']} slots); VRAM for slots {(torch.cuda.memory_allocated() - m0) / 2**30:.2f} GiB, "
                  f"prompt staging {r.stage_bytes / 2**30:.2f} GiB "
                  f"{'lent per prompt from the expert cache' if r.stage_lend else 'allocated'}", flush=True)
        self._ple_prev: dict[int, tuple[int, int]] = {}  # PLE n-gram predecessors per state slot
        self.cc = None  # the conversation cache (conv_cache.py): host tier only, it replaces vLLM's prefix cache
        # host tier: forward()'s hidden rows in one buffer of the step budget, allocated now. Per step it was the one
        # large allocation outside the prompt path's loan from the expert cache (88 MiB at 8992 tokens): after many
        # requests' lend / restore cycles it no longer fitted (11-01 gates: OOM on the first long prompt after
        # HumanEval at headroom 3800).
        self._out = None
        if self.kvs:
            n_max = vllm_config.scheduler_config.max_num_batched_tokens
            self._out = torch.zeros(n_max, self.c.n_embd, dtype=torch.float32, device=r.dev)
        self._prompt_lens = None  # per batch row, from strata_note_batch (the V2 runner, before each forward)
        if self.kvs:
            from . import conv_cache  # noqa: PLC0415
            if conv_cache.ON:
                self.cc = conv_cache.ConvCache(self, max_len)
                print(f"[strata server] conversation cache on: up to {conv_cache.N_CKPT} checkpoints of the recurrent "
                      f"state (prompt ends + every {conv_cache.EVERY} prompt tokens) in pinned RAM", flush=True)
        self._st = {"n": 0, "rows": 0.0, "pre": 0.0, "period": 0.0, "t_prev": None}
        self.mtp = None
        self._n_verify = 0
        self._pf_next: dict = {}  # PLE slot -> the position its next prompt chunk would start at (MTP)
        self._mtp_off: set = set()  # PLE slots whose drafter K/V missed positions (MTP solo): no drafts until reset
        self._win: dict = {}  # PLE slot -> the request's verify window awaiting its commit (strata_propose)
        self._mtp_tail: dict = {}  # PLE slot -> (residual row, cell) whose next token is still unknown
        self._batch: list = []  # PLE slot per batch row of the last forward
        if MTP:
            from .mtp import MtpDrafter, MtpShapeMismatch  # noqa: PLC0415

            with _f32_default():  # its buffers are FP32 like the runner's (vLLM's default dtype is BF16)
                m0 = torch.cuda.memory_allocated()
                try:
                    # MTP solo drafts for one request at a time: 2 seats cover a drafting request plus the next
                    # prompt being fed (each seat holds max_model_len cells: 0.4 GiB per 131k on Flash-Next)
                    seats = vllm_config.scheduler_config.max_num_seqs
                    self.mtp = MtpDrafter(r, MTP_RT, seats=min(seats, 2) if MTP_SOLO else seats)
                    print(f"[strata server] MTP drafter: {(torch.cuda.memory_allocated() - m0) / 2**30:.2f} GiB of VRAM",
                          flush=True)
                except MtpShapeMismatch as e:  # serve without the MTP drafter (n-gram drafting still applies)
                    self.mtp = None
                    print(f"[strata server] MTP drafter OFF: {e}", flush=True)
        self._aux_layers: tuple[int, ...] = ()  # DFlash2 taps (set_aux_hidden_state_layers)
        self._aux = None
        ACTIVE[:] = [self]
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)  # the dummy loader has something to touch

    # ---------------------------------------------------------------- vLLM hooks
    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        c = vllm_config.model_config.hf_text_config
        C = (2 * c.linear_num_key_heads * c.linear_key_head_dim + c.linear_num_value_heads * c.linear_value_head_dim)
        return ((C, c.linear_conv_kernel_dim - 1),
                (c.linear_num_value_heads, c.linear_value_head_dim, c.linear_key_head_dim))

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        return (torch.float32, torch.float32)

    @classmethod
    def get_mamba_state_copy_func(cls):
        """Copy funcs for prefix caching's align mode (state carried into each new block). vLLM pairs them with a
        group's state tensors by zip(), so a group with more tensors than funcs silently loses the rest. Both of our
        state groups share these: the GDN group (conv, temporal) uses the first two; the indexer + PLE group
        (pending rows, current row, pooled keys, counter, PLE history; _idx_shapes) needs all five (vLLM's copyable-prefix rule, tetnic-extended in v1/worker/mamba_utils.py). Before 10-16 only
        the GDN two were given: the pooled keys / counter / PLE history were not carried across 4464-token blocks and
        long prompts lost their early context with prefix caching on (NIAH at 28K failed)."""
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator  # noqa: PLC0415

        conv, temporal = MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()
        # the extra three (pooled keys, counter, PLE history) are whole per-request states like GDN's temporal one;
        # vLLM's fused copy path only accepts its own copy funcs, so they reuse `temporal` (same semantics)
        return (conv, temporal, temporal, temporal, temporal)

    @classmethod
    def _idx_shapes(cls, vllm_config: VllmConfig):
        c = vllm_config.model_config.hf_text_config
        ratio, dim = c.indexer_compress_ratio, c.indexer_head_dim
        n_blocks = 1 if KV_HOST_RESIDENT else vllm_config.model_config.max_model_len // ratio + 2
        return ((ratio - 1, dim), (1, dim), (n_blocks, dim), (1, 1)) + cls._ple_shapes(vllm_config)

    @classmethod
    def _ple_shapes(cls, vllm_config: VllmConfig):
        c = vllm_config.model_config.hf_text_config
        return (((c.ple_conv_kernel_size - 1) * c.ngram_size, c.hidden_size * c.hc_count),)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig) -> tuple[MambaSpec, ...]:
        """Every state kind (GDN, the QSA indexer + PLE history): the allocator pads their pages to the largest."""
        f32 = torch.float32
        return tuple(MambaSpec(shapes=sh, dtypes=tuple(f32 for _ in sh), block_size=-1)
                     for sh in (cls.get_mamba_state_shape_from_config(vllm_config), cls._idx_shapes(vllm_config)))

    def get_mrope_input_positions(self, input_tokens: list[int], mm_features) -> tuple[torch.Tensor, int]:
        """Text only: the three M-RoPE axes are the token position (as upstream's Qwen4ExpForCausalLM)."""
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(input_ids.numel(), self.c.n_embd, device=input_ids.device)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return {n for n, _ in self.named_parameters()}  # the weights came from the GGUF in __init__

    # ---------------------------------------------------------------- state views
    def _row_state(self, slots: dict[str, list[int]], tables: dict[int, torch.Tensor], q: int) -> RowState:
        """Request q's state: its slot in each state layer and its block table row in each QSA layer. Every layer's
        own metadata, never one layer's for all: vLLM's KV cache groups share one buffer and number their slots and
        blocks independently, so another group's index lands in memory a different layer owns."""
        if self.kvs:  # host tier: one seat, its state in fixed buffers (see _seat_state)
            st = self._seat_state()
            s_ple = slots[self.ple_layer.prefix][q]
            return RowState(gdn=st.gdn, qsa=st.qsa, ple_hist=st.ple_hist, ple_prev=self._ple_prev.get(s_ple, (-1, -1)))
        gdn = {}
        for layer, m in self.gdn.items():
            conv, ssm = m.kv_cache
            s = slots[m.prefix][q]
            gdn[layer] = {"conv": conv[s], "ssm": ssm[s]}
        qsa = {}
        for layer, m in self.qsa.items():
            tail, dead, pooled, bpos, _ = self.idx[layer].kv_cache
            s = slots[self.idx[layer].prefix][q]
            kv = self.kvs[layer] if self.kvs else {"k_q": m.k_q, "v_q": m.v_q, "k_s": m.k_s, "v_s": m.v_s,
                                                    "table": tables[layer][q].contiguous()}
            qsa[layer] = {**kv, "tail": tail[s], "dead": dead[s].view(-1),
                          "pooled": kv["pooled"] if "pooled" in kv else pooled[s],
                          "block_pos": bpos[s].view(-1).view(torch.int32)[:1]}
        s_ple = slots[self.ple_layer.prefix][q]
        hist = self.ple_layer.kv_cache[4][s_ple]
        return RowState(gdn=gdn, qsa=qsa, ple_hist=hist.view(-1), ple_prev=self._ple_prev.get(s_ple, (-1, -1)))

    def _seat_state(self) -> RowState:
        """Host tier (one request at a time): the seat's recurrent state in buffers of its own, shaped as one vLLM
        state slot, instead of the slot vLLM picks for each request. vLLM rotates its slots between requests, and the
        decode window graphs bake in the state's addresses: with a slot-keyed graph cache every request captured
        three new window graph sets (~58 MiB of VRAM, never reused; 11-01 mem32: free VRAM 369 -> 19 MiB over five
        short requests, then an OOM). With fixed buffers the key is constant and each window size is captured once."""
        st = getattr(self, "_seat", None)
        if st is not None:
            return st
        gdn = {}
        for layer, m in self.gdn.items():
            conv, ssm = m.kv_cache
            gdn[layer] = {"conv": torch.zeros_like(conv[0]), "ssm": torch.zeros_like(ssm[0])}
        qsa = {}
        for layer in self.qsa:
            tail, dead, _pooled, bpos, _ = self.idx[layer].kv_cache
            kv = self.kvs[layer]
            qsa[layer] = {**kv, "tail": torch.zeros_like(tail[0]), "dead": torch.zeros_like(dead[0]).view(-1),
                          "pooled": kv["pooled"],
                          "block_pos": torch.zeros_like(bpos[0]).view(-1).view(torch.int32)[:1]}
        hist = torch.zeros_like(self.ple_layer.kv_cache[4][0]).view(-1)
        self._seat = RowState(gdn=gdn, qsa=qsa, ple_hist=hist)
        n = sum(t.numel() * t.element_size() for d in gdn.values() for t in d.values()) + hist.numel() * 4
        print(f"[strata server] host tier seat state: {n / 2**20:.0f} MiB in fixed buffers (constant graph keys)",
              flush=True)
        return self._seat

    def _zero(self, rs: RowState):
        for st in rs.gdn.values():
            st["conv"].zero_()
            st["ssm"].zero_()
        for st in rs.qsa.values():
            for k in ("tail", "dead", "pooled", "block_pos"):
                st[k].zero_()
        rs.ple_hist.zero_()
        for st in self.kvs.values():
            self.r.ops.kv_stream_reset(st["table"], st["map"], st["n_slots"])

    def strata_note_batch(self, input_batch, req_states=None, all_rows=None) -> None:
        """Called by the V2 model runner right before forward(): each row's prompt length and where its prompt tokens
        are (the conversation cache picks the conversation a request continues from its whole prompt). all_rows[q]:
        row q asks for prompt logprobs, so every prompt row needs its head input (not only the last)."""
        self._all_rows = list(all_rows) if all_rows is not None else None
        try:
            self._prompt_lens = [int(x) for x in input_batch.prefill_len_np[:input_batch.num_reqs]]
            self._prompt_rows = [int(x) for x in input_batch.idx_mapping_np[:input_batch.num_reqs]]
        except AttributeError:
            self._prompt_lens = self._prompt_rows = None
        self._req_states = req_states
        self._ib = input_batch  # the next forward's batch (host mirrors); the forward takes it once

    # ---------------------------------------------------------------- host mirrors (VLLM_STRATA_MIRRORS)
    _ib = None
    _slot_groups = None  # state layer prefix -> index of its KV-cache group's metadata object

    def _decode_only(self, ib, gmd, n_tok: int) -> bool:
        """One plain decode row per request and nothing else: no prefill chunk, no drafts, no spec decodes, no padding
        (judged from host data only)."""
        n = ib.num_reqs
        sm = gmd.spec_sequence_masks_cpu
        return bool(n > 0 and n_tok == n and ib.num_tokens == n and ib.num_reqs_after_padding == n
                    and len(ib.req_ids) == n and not ib.has_prefill and not ib.num_draft_tokens
                    and not (gmd.num_spec_decodes or 0) and (sm is None or not bool(sm.any()))
                    and gmd.has_initial_state is None and gmd.num_decodes == n)

    def _mirror_get(self, ib, state_layers):
        """(qsl, pos, slots) of a decode-only step from the host, or None when any row is not vouched for: its slots
        were read from the device on an earlier decode-only step of the SAME request (same request id on the same
        request row) and its position is that step's + 1 per step since (no step of another kind in between: those
        clear the mirror)."""
        mm, groups = self.__dict__.setdefault("_slot_mirror", {}), self._slot_groups
        if groups is None:
            return None
        n = ib.num_reqs
        rows = [int(x) for x in ib.idx_mapping_np[:n]]
        pos = [int(x) for x in ib.num_computed_tokens_np[:n]]  # a decode row's position = its computed tokens
        ent = []
        for q in range(n):
            e = mm.get(rows[q])
            if e is None or e[0] != ib.req_ids[q] or e[1] + 1 != pos[q]:
                return None
            ent.append(e)
        for q, e in enumerate(ent):
            mm[rows[q]] = (e[0], pos[q], e[2])
        cols = [[e[2][g] for e in ent] for g in range(len(ent[0][2]))]
        return (ib.query_start_loc_np[:n + 1].tolist(), pos, {m.prefix: cols[groups[m.prefix]] for m in state_layers})

    def _mirror_learn(self, ib, md, state_layers, pos, slots):
        """After a decode-only step's device reads: each row's slots (one per metadata object) and position."""
        mm = self.__dict__.setdefault("_slot_mirror", {})
        gid: dict[int, int] = {}
        groups = {m.prefix: gid.setdefault(id(md[m.prefix]), len(gid)) for m in state_layers}
        if groups != self._slot_groups:
            mm.clear()
            self._slot_groups = groups
        firsts = [next(p for p, g in groups.items() if g == i) for i in range(len(gid))]
        for q in range(ib.num_reqs):
            mm[int(ib.idx_mapping_np[q])] = (ib.req_ids[q], int(pos[q]), tuple(int(slots[p][q]) for p in firsts))

    def _mirror_check(self, mir, qsl, pos, slots):
        bad = [name for name, a, b in (("qsl", mir[0], qsl), ("pos", mir[1], pos), ("slots", mir[2], slots))
               if a != b]
        st = self.__dict__.setdefault("_mirror_stat", [0, 0])
        st[0] += 1
        if bad:
            st[1] += 1
            if st[1] <= 8:
                print(f"[strata mirrors] MISMATCH {bad}: host qsl {mir[0]} pos {mir[1]} slots "
                      f"{sorted(set(map(tuple, mir[2].values())))} | device qsl {qsl} pos {pos} slots "
                      f"{sorted(set(map(tuple, slots.values())))}", flush=True)
        if st[0] % 1024 == 0:
            print(f"[strata mirrors] check: {st[0]} mirrored steps, {st[1]} mismatches", flush=True)

    def _full_prompt(self, q: int):
        """Row q's whole prompt (the runner's token rows), or None."""
        rs = getattr(self, "_req_states", None)
        if rs is None or not self._prompt_rows or q >= len(self._prompt_rows):
            return None
        return rs.all_token_ids.gpu[self._prompt_rows[q], :self._prompt_lens[q]].cpu().numpy()

    # ---------------------------------------------------------------- forward
    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors=None,
                inputs_embeds=None, **kwargs):
        out = self._forward_rows_all(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        if not self._aux_layers:
            return out
        n = out.shape[0]
        if n > self._aux.shape[1]:
            raise RuntimeError(f"DFlash2 taps: {n} rows exceed the tap buffer ({self._aux.shape[1]})")
        return out, [self._aux[k, :n] for k in range(len(self._aux_layers))]

    @torch.inference_mode()
    @_in_f32
    def _forward_rows_all(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors=None,
                          inputs_embeds=None, **kwargs) -> torch.Tensor:
        t_fwd = time.perf_counter()
        n_tok = input_ids.numel()
        ib, self._ib = self._ib, None  # this forward's batch, if strata_note_batch announced it
        if positions.dim() == 2:  # M-RoPE [3, n]: text positions are the same on every axis
            positions = positions[0]
        if self._out is not None and n_tok <= self._out.shape[0]:
            out = self._out[:n_tok]  # host tier: one buffer for every step (see __init__)
            out.zero_()
        else:
            out = torch.zeros(n_tok, self.c.n_embd, dtype=torch.float32, device=input_ids.device)
        md = get_forward_context().attn_metadata
        if isinstance(md, list):
            md = md[0]
        if not isinstance(md, dict) or not md:
            return out  # the memory-profiling run: no caches bound yet
        gmd = md[next(iter(self.gdn.values())).prefix]
        amd = md[next(iter(self.qsa.values())).prefix]
        state_layers = [*self.gdn.values(), *self.idx.values()]
        dec_only = MIRRORS and ib is not None and self._decode_only(ib, gmd, n_tok)
        mir = self._mirror_get(ib, state_layers) if dec_only else None
        if mir is None or MIRRORS_CHECK:  # the device reads (every step unless the mirrors vouch for it)
            qsl = amd.query_start_loc.cpu().tolist()
            n_req = len(qsl) - 1
            # layers of one KV-cache group share one metadata object: read each object's slots once (one
            # device->host copy per group instead of one per state layer; tetnic 2026-12-09)
            by_md: dict[int, list[int]] = {}
            slots = {}
            for m in state_layers:
                md_l = md[m.prefix]
                got = by_md.get(id(md_l))
                if got is None:
                    got = by_md[id(md_l)] = _request_slots(md_l, n_req)
                slots[m.prefix] = got
            has_init = gmd.has_initial_state.cpu().tolist() if gmd.has_initial_state is not None else None
            pos = positions.cpu().tolist()
            if mir is not None:
                self._mirror_check(mir, qsl, pos, slots)
            if dec_only:
                self._mirror_learn(ib, md, state_layers, pos, slots)
            elif MIRRORS:
                self.__dict__.setdefault("_slot_mirror", {}).clear()  # another kind of step: vouch for nothing
        else:
            qsl, pos, slots = mir
            n_req = len(qsl) - 1
            has_init = None  # decode-only: gmd.has_initial_state is None (_decode_only)
        if self.kvs and n_req > 1:
            raise RuntimeError(f"KV host tier serves one request at a time, got {n_req}")
        sp = slots[self.ple_layer.prefix]
        ids = input_ids.cpu().tolist()
        # per QSA layer: its group's block table as half-page ids (the K half; V is the pool shifted by one)
        bt_by: dict[int, torch.Tensor] = {}
        bts = {}
        for layer, m in self.qsa.items():
            bt = md[m.prefix].block_table
            got = bt_by.get(id(bt))
            if got is None:
                got = bt_by[id(bt)] = bt.to(torch.int32) * 2
            bts[layer] = got
        r = self.r
        if not self.kvs:  # host tier: the streamed pools keep Strata's 4-cell page
            self.qs[8] = next(iter(self.qsa.values())).page
        if os.environ.get("VLLM_STRATA_DEBUG") and not getattr(self, "_dbg", False):
            self._dbg = True
            m0 = next(iter(self.qsa.values()))
            bt = next(iter(bts.values()))
            print(f"[strata dbg] kv {tuple(m0.kv_cache.shape)} stride {m0.kv_cache.stride()} k_q {tuple(m0.k_q.shape)} "
                  f"qs page {self.qs[8]} cfg block {self.vllm_config.cache_config.block_size} scales "
                  f"{tuple(m0.k_s.shape)} table0 {tuple(bt.shape)} row0 {bt[0, :8].tolist()} qsl {qsl} "
                  f"slots {sorted(set(map(tuple, slots.values())))[:6]} num_decodes {gmd.num_decodes} has_init {has_init} pos0 {pos[:4]}",
                  flush=True)
            for name, t in (("tail", self.idx[next(iter(self.idx))].kv_cache[0]), ("ssm", next(iter(self.gdn.values())).kv_cache[1])):
                print(f"[strata dbg] {name} {tuple(t.shape)} stride {t.stride()}", flush=True)
        n_dec = gmd.num_decodes + (gmd.num_spec_decodes or 0)
        spec_mask = gmd.spec_sequence_masks_cpu.tolist() if gmd.spec_sequence_masks_cpu is not None else \
            [q < (gmd.num_spec_decodes or 0) for q in range(n_req)]
        # has_initial_state leaves out the spec-decode requests (gdn_attn: has_initial_state[~spec_sequence_masks]):
        # map it back to batch order (tetnic 2026-12-09: with more than one seat a new prompt meets verify windows)
        if has_init is not None and len(has_init) != n_req:
            it = iter(has_init)
            has_init = [True if spec_mask[q] else next(it) for q in range(n_req)]
        dec = []  # (row state, token, position, out row, PLE slot)
        self._batch = [int(x) for x in sp]
        # verify windows in this forward: only with more than one does a window's state need parking until its commit
        self._n_verify = sum(1 for q in range(n_req) if spec_mask[q] and qsl[q + 1] - qsl[q] > 1
                             and not all(t < 0 for t in ids[qsl[q] + 1:qsl[q + 1]]))
        all_rows = getattr(self, "_all_rows", None)
        for q in range(n_req):
            a, b = qsl[q], qsl[q + 1]
            if LAZY_ROWS and not self.kvs:
                rs = _LazyRowState(lambda q=q: self._row_state(slots, bts, q),
                                   self._ple_prev.get(slots[self.ple_layer.prefix][q], (-1, -1)),
                                   lambda layer, q=q: bts[layer][q])
            else:
                rs = self._row_state(slots, bts, q)
            # prompt logprobs: every prompt row's head input, not only the chunk's last (tetnic 11-05: the other rows
            # were zero -> uniform logits -> -ln(vocab) = -12.42 for every prompt token)
            need_rows = bool(all_rows and q < len(all_rows) and all_rows[q])
            r.rows_out = (lambda R, i0, n, a=a: r.head_rows(R, n, out[a + i0:a + i0 + n])) if need_rows else None
            if self.cc is not None and (spec_mask[q] and b - a > 1 or q < n_dec and b - a == 1):
                self.cc.decode_rows(pos[a], ids[a:b])
            if spec_mask[q] and b - a > 1 and all(t < 0 for t in ids[a + 1:b]):
                # tetnic 2026-12-09: no drafts this step (MTP solo, below): one decode row, batched with the others
                dec.append((rs, ids[a], pos[a], a, int(sp[q]), tuple(v[q] for v in slots.values())))
                continue
            if spec_mask[q] and b - a > 1:  # an MTP verify window: kept pending until strata_propose commits it
                self._verify(rs, ids[a:b], pos[a], int(sp[q]), out[a:b], tuple(v[q] for v in slots.values()),
                             row0=a)
                continue
            if q < n_dec and b - a == 1:  # a decode row
                dec.append((rs, ids[a], pos[a], a, int(sp[q]), tuple(v[q] for v in slots.values())))
                continue
            # a prefill chunk on the request's state, zeroed if the request is new
            # has_initial_state covers every request of the batch, decodes included (one entry per request)
            if self.cc is not None:
                s_ple = int(sp[q])
                plen = self._prompt_lens[q] if self._prompt_lens and q < len(self._prompt_lens) else pos[a] + b - a

                def _compute(rs_, toks_, p0_, s_ple=s_ple):
                    if self.mtp is not None:
                        self._prefill_mtp(rs_, toks_, p0_, s_ple)
                    else:
                        with r.bound(rs_, p0_), self._qsa_pages():
                            r.prefill(toks_)
                            self._ple_prev[s_ple] = tuple(r.ple_prev)

                def _zero_req(rs_, s_ple=s_ple):
                    if self.mtp is not None:
                        self.mtp.bind(s_ple, fresh=True)
                        self._mtp_off.discard(s_ple)
                    self._zero(rs_)
                    rs_.ple_prev = (-1, -1)
                    self._ple_prev.pop(s_ple, None)

                new_req = has_init is not None and not has_init[q]
                self.cc.prefill_chunk(rs, ids[a:b], pos[a], s_ple, new_req, plen, _compute, _zero_req,
                                      full=self._full_prompt(q) if new_req else None, no_reuse=need_rows)
                out[b - 1] = r.last_mixed
                continue
            if has_init is not None and not has_init[q]:
                self._zero(rs)
                rs.ple_prev = (-1, -1)
            if self.mtp is not None:
                if has_init is not None and not has_init[q]:
                    self.mtp.bind(int(sp[q]), fresh=True)  # a new request on this slot: its drafter seat restarts
                    self._mtp_off.discard(int(sp[q]))
                    # a verify window / prompt tail left open by the seat's previous request (or a warmup step):
                    # strata_propose would commit it onto this request's state at the old positions, so greedy
                    # output depended on what ran before (tetnic 2026-11-01)
                    self._win.pop(int(sp[q]), None)
                    self._mtp_tail.pop(int(sp[q]), None)
                self._prefill_mtp(rs, ids[a:b], pos[a], int(sp[q]))
            else:
                with r.bound(rs, pos[a]), self._qsa_pages():
                    r.tap_base = a  # DFlash2: the chunk's tap rows land at its batch rows
                    r.prefill(ids[a:b])
                    self._ple_prev[int(sp[q])] = tuple(r.ple_prev)
            out[b - 1] = r.last_mixed
            if os.environ.get("VLLM_STRATA_DEBUG"):
                lg = self.compute_logits(r.last_mixed.view(1, -1))
                print(f"[strata dbg] prefill req {q}: {b - a} tokens ids[:6] {ids[a:a + 6]} ... {ids[b - 3:b]} pos "
                      f"{pos[a]}..{pos[b - 1]} -> argmax {int(lg.argmax())} (top logit {float(lg.max()):.2f}) "
                      f"mixed norm {float(r.last_mixed.norm()):.2f} | n_dec {n_dec} has_init {has_init} qsl {qsl} "
                      f"slots {sorted({v[q] for v in slots.values()})} table {bts[next(iter(bts))][q, :4].tolist()}",
                      flush=True)
        r.rows_out = None
        t_rows = time.perf_counter()
        for rs, tok, p, row, s_ple, sk in (dec if self.kvs else []):
            key = self._row_tables([(rs, None, None, None, None, sk)])
            with r.bound(rs, p), self._qsa_pages():
                r.window([tok], graph_key=key)
                out[row] = r.mixed[0]
                if self._aux is not None:
                    self._aux[:, row].copy_(r.taps[:, 0])
                r.commit(1)
            self._ple_prev[s_ple] = (rs.ple_prev[1], tok)
        for g0 in range(0, 0 if self.kvs else len(dec), MAX_ROWS):
            grp = dec[g0:g0 + MAX_ROWS]
            key = self._row_tables(grp)
            with self._qsa_pages():
                r.forward_rows([d[1] for d in grp], [d[2] for d in grp], [d[0] for d in grp], graph_key=key)
            for j, (rs, tok, _, row, s_ple, _) in enumerate(grp):
                out[row] = r.mixed[j]
                if self._aux is not None:
                    self._aux[:, row].copy_(r.taps[:, j])
                self._ple_prev[s_ple] = (rs.ple_prev[1], tok)
        if STEP_TIMING and dec and len(dec) == n_req:
            torch.cuda.current_stream().synchronize()
            t_end = time.perf_counter()
            st = self._st
            st["n"] += 1
            st["pre"] += t_rows - t_fwd
            st["rows"] += t_end - t_rows
            if st["t_prev"] is not None:
                st["period"] += t_fwd - st["t_prev"]
            st["t_prev"] = t_end
            if st["n"] % 64 == 0:
                n = 64
                print(f"[strata step timing] decode-only steps ({len(dec)} rows) over {n}: forward_rows "
                      f"{st['rows'] / n * 1e3:.1f} ms, before it (metadata, state views) {st['pre'] / n * 1e3:.1f} ms, "
                      f"between forwards (vLLM: logits, sampling, scheduling) {st['period'] / n * 1e3:.1f} ms",
                      flush=True)
                for k in ("rows", "pre", "period"):
                    st[k] = 0.0
        elif STEP_TIMING:
            self._st["t_prev"] = None
        return out

    # ---------------------------------------------------------------- MTP
    def _multi_seat(self) -> bool:
        return self.vllm_config.scheduler_config.max_num_seqs > 1

    def _verify(self, rs: RowState, rows: list[int], p0: int, s_ple: int, out_rows: torch.Tensor, key: tuple,
                row0: int = -1):
        """The verify rows [last token, drafts] as one runner window on the request's state; the window stays open
        (the state is untouched until commit) until strata_propose learns how many rows were accepted. Graphed per
        slot set (block tables copied into the fixed row-0 buffers)."""
        r = self.r
        n = next((i for i, t in enumerate(rows) if t < 0), len(rows))  # drafts after an early stop are -1
        rows = rows[:n]
        t0 = self._mt_t()
        key = self._row_tables([(rs, None, None, None, None, key)])
        with r.bound(rs, p0), self._qsa_pages():
            r.window(rows, graph_key=key)
            out_rows[:n].copy_(r.mixed[:n])
            if self._aux is not None and row0 >= 0:  # DFlash2 taps of the verify rows
                self._aux[:, row0:row0 + n].copy_(r.taps[:, :n])
            if self._n_verify > 1 or len(self._batch) > 1:
                r.stash_window(s_ple)  # other rows of this batch run next and reuse the window's buffers
        self._win[s_ple] = (rs, rows, p0)
        self._mt_add("verify", t0, n)

    def _prefill_mtp(self, rs: RowState, toks: list[int], p0: int, s_ple: int):
        """A prompt chunk through the runner's prompt path (chunked prefill, or windows when short), feeding every
        row's final residual to the drafter's own K/V (the lab loop's prompt_into) in groups of up to MT rows; the
        chunk's last row waits for its next token (the next chunk's first, or the first sample)."""
        r, m, MT = self.r, self.mtp, self.r.MT
        n_all = len(toks)
        # a prompt chunk that does not continue this slot's last one is a new request, also when vLLM restored its
        # prefix from the cache (has_initial_state is then true): its drafter seat and solo mark restart
        if self._pf_next.get(s_ple) != p0:
            m.bind(s_ple, fresh=True)
            self._mtp_off.discard(s_ple)
        else:
            m.bind(s_ple)
        self._pf_next[s_ple] = p0 + n_all

        def feed(R, i0, n):
            n_front = n if i0 + n < n_all else n - 1
            saved, r.qs = r.qs, self.qs_own  # inside _qsa_pages: the drafter's pool keeps the runner's page size
            try:
                for g in range(0, n_front, MT):
                    k = min(MT, n_front - g)
                    m.front(R[g:g + k], toks[i0 + g + 1:i0 + g + 1 + k], list(range(p0 + i0 + g, p0 + i0 + g + k)))
            finally:
                r.qs = saved
            if i0 + n >= n_all:
                self._mtp_tail[s_ple] = (R[n - 1].clone(), p0 + n_all - 1)

        with r.bound(rs, p0), self._qsa_pages():
            tail = self._mtp_tail.pop(s_ple, None)
            if tail is not None:
                saved, r.qs = r.qs, self.qs_own
                try:
                    m.front(tail[0].view(1, -1), [toks[0]], [tail[1]])
                finally:
                    r.qs = saved
            r.prefill(toks, on_rows=feed)
            self._ple_prev[s_ple] = tuple(r.ple_prev)

    # ---------------------------------------------------------------- DFlash2 (tetnic 2026-12-13)
    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        n = self.c.n_layer
        return (2, n // 2, n - 3)

    def set_aux_hidden_state_layers(self, layers) -> None:
        """An external drafter (DFlash2) reads the attention input (the HC-mixed block input) of these blocks for every
        row of each forward: prompt rows, decode rows and verify rows. Called once, after load, before any capture."""
        layers = tuple(int(x) for x in layers)
        sc = self.vllm_config.scheduler_config
        spec = self.vllm_config.speculative_config
        k = spec.num_speculative_tokens if spec is not None else 0
        rows = sc.max_num_batched_tokens + sc.max_num_seqs * (k + 1) + 64
        dt = self.vllm_config.model_config.dtype
        self._aux = torch.zeros(len(layers), rows, self.c.n_embd, dtype=dt, device=self.r.dev)
        self._aux_layers = layers
        self.r.set_taps(layers, self._aux)
        self._dense_head_and_embed(dt)
        print(f"[strata server] DFlash2 taps: blocks {layers}, buffer {rows} rows "
              f"({self._aux.numel() * self._aux.element_size() / 2**20:.0f} MiB)", flush=True)

    def _dense_head_and_embed(self, dt: torch.dtype) -> None:
        """Dense copies of the GGUF token embedding and LM head, as the modules a drafter shares with its target: the
        DFlash2 drafter ships neither, and on SM70 it only takes an unquantized head (its candidate top-k reads the
        weight rows). ~0.95 GiB each at fp16 for a 248k vocabulary; they come out of the expert cache's headroom."""
        import sys  # noqa: PLC0415

        try:
            import gguf  # noqa: PLC0415
        except ImportError:
            extra = os.environ.get("VLLM_STRATA_GGUF_PY")
            if not extra:
                raise RuntimeError("DFlash2 on this path dequantizes the head with the `gguf` package: install it or "
                                   "set VLLM_STRATA_GGUF_PY to a directory that holds it") from None
            sys.path.insert(0, extra)
            import gguf  # noqa: PLC0415
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead  # noqa: PLC0415

        g, n = self.r.fn.g, self.c.n_embd
        dense = {}
        for name in ("output.weight",):
            t = g.info(name)
            raw = g.raw(name)
            raw = raw.numpy() if hasattr(raw, "numpy") else np.asarray(raw)
            w = gguf.quants.dequantize(raw.reshape(-1), gguf.GGMLQuantizationType(t.type_id))
            dense[name] = torch.from_numpy(np.ascontiguousarray(w.reshape(-1, n))).to(dt)
        vocab = dense["output.weight"].shape[0]
        head = ParallelLMHead(vocab, n, bias=False, params_dtype=dt)
        with torch.no_grad():
            head.weight[:vocab].copy_(dense["output.weight"])
        del dense
        self.model = nn.Module()
        # The drafter's input embedding reads the GGUF table with the target's own kernel: no 0.97 GiB fp16 copy
        # (12-13: that copy left the k=3 run 248 MiB short in a prompt's MoE prefill).
        self.model.embed_tokens = _GgufEmbedding(self.r, dt)
        self.lm_head = head.to(self.r.dev)
        # Only the drafter reads this head (the target computes its logits from the GGUF head): with
        # VLLM_SM70_DFLASH2_LM_HEAD_FP8 the drafter packs an FP8 copy and frees this FP16 storage, as for a late head.
        self.lm_head._dense_head_is_scratch = True
        # Pack now, while the GPU still has the room: a shared head is otherwise packed at its first draft, after the
        # KV cache took the memory the packing temporaries need.
        from vllm.model_executor.layers.sm70_dflash2_topk import maybe_prepare_sm70_lm_head
        packed = maybe_prepare_sm70_lm_head(self.lm_head)
        torch.cuda.empty_cache()
        print(f"[strata server] DFlash2: LM head packed for the drafter: {packed}, "
              f"FP8: {getattr(self.lm_head, '_sm70_fp8_lm_head', None) is not None}", flush=True)
        print(f"[strata server] DFlash2: GGUF embedding + dense LM head {vocab} x {n} {dt} on the GPU", flush=True)

    @torch.inference_mode()
    def strata_commit(self, num_sampled: list[int]) -> None:
        """An external drafter (DFlash2): commit each open verify window to its accepted rows (num_sampled = accepted
        drafts + 1), as strata_propose does when there is no MTP drafter; the drafts come from the drafter."""
        r = self.r
        for q, s_ple in enumerate(self._batch):
            w = self._win.pop(s_ple, None)
            if w is not None and q < len(num_sampled) and num_sampled[q] > 0:
                rs, rows, p0 = w
                with r.bound(rs, p0), self._qsa_pages():
                    if self._multi_seat():
                        r.restore_window(s_ple)
                    r.commit(min(num_sampled[q], len(rows)))
                    self._ple_prev[s_ple] = tuple(r.ple_prev)

    @torch.inference_mode()
    def strata_propose(self, num_sampled: list[int], last_sampled: list[int], k: int) -> list[list[int]]:
        """Per batch row of the last forward: commit its verify window to the accepted rows (num_sampled = accepted
        drafts + 1), feed the kept rows to the drafter, then chain k drafts (the lab loop, mtp_test.py)."""
        r, m = self.r, self.mtp
        drafts = []
        # tetnic 2026-12-09, VLLM_STRATA_MTP_SOLO (1): draft only while one request runs. On one V100 a verify window
        # is per request (T rows each, serial), so with 2+ requests batched 1-row decodes win (4 users: 49 tok/s
        # aggregate with MTP vs 99 without). Lossless either way: drafts only change how many rows a step verifies.
        solo = MTP_SOLO and len(self._batch) > 1
        if m is None or solo:
            # no drafter for this model (MTP artifact refused): commit each open verify window to its accepted rows
            # and draft nothing, so a speculative config degrades to plain decode instead of wedging the next
            # window ("commit() the previous window first"). Claude 12-09.
            for q, s_ple in enumerate(self._batch):
                w = self._win.pop(s_ple, None)
                if w is not None and q < len(num_sampled) and num_sampled[q] > 0:
                    rs, rows, p0 = w
                    with r.bound(rs, p0), self._qsa_pages():
                        if self._multi_seat():
                            r.restore_window(s_ple)
                        r.commit(min(num_sampled[q], len(rows)))
                        self._ple_prev[s_ple] = tuple(r.ple_prev)
                drafts.append([-1] * k)
                if solo:
                    self._mtp_tail.pop(s_ple, None)  # its drafter K/V misses these positions: no drafts until a new request
                    self._mtp_off.add(s_ple)
            return drafts
        for q, s_ple in enumerate(self._batch):
            if s_ple in self._mtp_off:  # skipped positions while batched: the drafter would chain from stale K/V
                drafts.append([-1] * k)
                continue
            if q >= len(num_sampled) or num_sampled[q] <= 0:
                drafts.append([-1] * k)
                continue
            x = last_sampled[q]
            m.bind(s_ple)
            w = self._win.pop(s_ple, None)
            if w is not None:
                rs, rows, p0 = w
                a = min(num_sampled[q], len(rows))
                t0 = self._mt_t()
                with r.bound(rs, p0), self._qsa_pages():
                    if self._multi_seat():
                        r.restore_window(s_ple)
                    r.commit(a)
                    self._ple_prev[s_ple] = tuple(r.ple_prev)
                t0 = self._mt_add("commit", t0, a)
                m.front(r.R, rows[1:a] + [x], list(range(p0, p0 + a)))
                d, pr, Rm = m.rest(a - 1)
                self._mt_add("feed", t0)
                nxt = p0 + a
            else:
                tail = self._mtp_tail.pop(s_ple, None)
                if tail is None:
                    drafts.append([-1] * k)
                    continue
                m.front(tail[0].view(1, -1), [x], [tail[1]])
                d, pr, Rm = m.rest(0)
                nxt = tail[1] + 1
            row = []
            t0 = self._mt_t()
            while True:
                if float(pr.item()) < (MTP_MIN_P if row else MTP_MIN_P_FIRST):
                    row += [-1] * (k - len(row))
                    break
                row.append(int(d.item()))
                if len(row) == k:
                    break
                m.front(Rm.view(1, -1), [row[-1]], [nxt + len(row) - 1])
                d, pr, Rm = m.rest(0)
            self._mt_add("draft", t0, sum(1 for t in row if t >= 0))
            drafts.append(row)
        self._mt_report()
        return drafts

    # VLLM_STRATA_STEP_TIMING: the MTP step split (verify window, commit, feeding the drafter, the draft chain)
    def _mt_t(self):
        if not STEP_TIMING:
            return 0.0
        torch.cuda.current_stream().synchronize()
        return time.perf_counter()

    def _mt_add(self, key: str, t0: float, n: int = 0):
        if not STEP_TIMING:
            return 0.0
        t = self._mt_t()
        st = self.__dict__.setdefault("_mts", {})
        a = st.setdefault(key, [0.0, 0])
        a[0] += t - t0
        a[1] += n
        return t

    def _mt_report(self):
        if not STEP_TIMING:
            return
        st = self.__dict__.setdefault("_mts", {})
        st["steps"] = st.get("steps", 0) + 1
        if st["steps"] % 64:
            return
        parts = [f"{k} {v[0] / 64 * 1e3:.1f} ms ({v[1] / 64:.2f}/step)" for k, v in st.items() if k != "steps"]
        print(f"[strata mtp timing] per step over 64: " + ", ".join(parts), flush=True)
        if os.environ.get("VLLM_STRATA_RUNNER_PROF") == "1":
            print(f"[strata mtp timing] runner windows: {self.r.prof_report()} | VRAM expert slots "
                  f"{self.r.n_gpu_experts}, hit rate {self.r.store.hits[0] / max(self.r.store.hits[1], 1):.0%}", flush=True)
        for k in list(st):
            if k != "steps":
                st[k] = [0.0, 0]

    def _row_tables(self, grp) -> tuple:
        """Point row j's QSA tables at fixed buffers (row j, layer) holding this step's block table rows, so a row's
        every state tensor has a fixed address for its slots: the graph key of the group = its rows' slots."""
        if self.kvs:  # one seat in fixed buffers (_seat_state) and fixed residency tables: one key per window size
            return ("seat",) * len(grp)
        key = tuple(d[5] for d in grp)
        buf = getattr(self, "_tbuf", None)
        if (buf is not None and (len(grp), key) in self.r.row_graphs
                and all(isinstance(d[0], _LazyRowState) and not d[0].built for d in grp)):
            # tetnic 2026-12-13: the group's graphs exist: refresh the fixed table buffers from the step's tables
            # without building the rows (the same rows _row_state would take: tables[layer][q])
            rows = [[d[0].table_row(layer) for layer in self.qsa] for d in grp]
            if max(t.numel() for r_ in rows for t in r_) <= buf.shape[2]:
                for j, r_ in enumerate(rows):
                    for li, t in enumerate(r_):
                        buf[j, li, :t.numel()].copy_(t)
                return key
        width = max(st["table"].numel() for d in grp for st in d[0].qsa.values())
        buf = getattr(self, "_tbuf", None)
        if buf is None or buf.shape[2] < width:
            buf = self._tbuf = torch.zeros(MAX_ROWS, len(self.qsa), width, dtype=torch.int32, device="cuda")
            self.r.row_graphs.clear()  # graphs captured on the old buffers
            self.r.row_seen.clear()
        for j, d in enumerate(grp):
            for li, st in enumerate(d[0].qsa.values()):
                t = st["table"]
                buf[j, li, :t.numel()].copy_(t)
                st["table"] = buf[j, li]
        return tuple(d[5] for d in grp)

    def _qsa_pages(self):
        """The runner's QSA shape list with vLLM's block size as the page."""
        import contextlib  # noqa: PLC0415

        @contextlib.contextmanager
        def ctx():
            saved = self.r.qs
            self.r.qs = self.qs
            try:
                yield
            finally:
                self.r.qs = saved
        return ctx()

    @_in_f32
    def take_cached_tokens(self) -> list[int]:
        """Reused prompt tokens of the prompts the conversation cache finished since the last call (one seat:
        at most one per step). The runner reports them as the request's cached tokens."""
        if self.cc is None or not self.cc.done_reused:
            return []
        out, self.cc.done_reused = self.cc.done_reused, []
        return out

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if os.environ.get("VLLM_STRATA_DEBUG") and hidden_states.shape[0] and not getattr(self, "_dbg_cl", False):
            self._dbg_cl = True
            print(f"[strata dbg] compute_logits in {tuple(hidden_states.shape)} {hidden_states.dtype} "
                  f"norms {[round(float(x), 2) for x in hidden_states.float().norm(dim=-1)[:4]]}", flush=True)
        hidden_states = hidden_states.float()
        """hidden_states: the head-mixed rows forward() returned; the head is the native IQ4_XS GEMV."""
        r, c = self.r, self.c
        ty, w = r.w["output.weight"]
        n = hidden_states.shape[0]
        logits = torch.empty(n, c.vocab, device=hidden_states.device)
        for i in range(0, n, 8):
            m = min(8, n - i)
            x = hidden_states[i:i + m].contiguous()
            r.ops.quantize_q8_1(x, r.q8, c.n_embd, m)
            r.ops.mmvq(ty, w, r.q8, logits[i:i + m], c.n_embd, c.vocab, m)
        return logits

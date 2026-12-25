# SPDX-License-Identifier: Apache-2.0
"""Flash-Next (qwen4exp GGUF) weights for the Strata-kernel path, read straight from the GGUF.

Three destinations, nothing re-quantized (a Strata native pack is these same bytes rearranged, checked tensor by
tensor in tests/kernels/strata/test_loader.py):
  dense    every tensor but the routed experts and the PLE table, as zero-copy views (the model moves them to VRAM)
  experts  per layer one arena [n_expert, blob] in the native blob layout [gate rows | up rows | down rows] that both
           native_expert_grouped (GPU) and the CPU pool read; pinned host memory, filled from the three GGUF stacks
  PLE      the per-layer token embedding table (shard 2, ~29 GB) stays a memory map; rows are gathered per token
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import os

import numpy as np
import torch

from .gguf_index import GGUFIndex

ARCH = "qwen4exp"
# The PLE table's formats in _strata_C's PleFormat order (ngram.hpp); F8_E4M3 is stored as GGUF I8.
PLE_FORMATS = ("IQ4_NL", "Q5_0", "I8", "Q5_1", "Q8_0", "Q4_0", "BF16")


@dataclasses.dataclass(frozen=True)
class FlashNextConfig:
    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_rot: int
    rope_base: float
    rms_eps: float
    n_expert: int
    n_expert_used: int
    n_ff: int
    n_ff_shared: int
    full_attention_interval: int
    ssm_conv_kernel: int
    ssm_state: int
    ssm_groups: int
    ssm_heads: int
    ssm_inner: int
    hc: int
    hc_lr: int
    idx_n_head: int
    idx_dim: int
    idx_top_k: int
    compress_ratios: tuple[int, ...]
    ple_layers: tuple[int, ...]
    ple_dim: int
    ple_consts: tuple[int, ...]
    context_length: int
    vocab: int
    # Per-layer kind from the GGUF when it has one (qwen4exp.attention.recurrent_layers: True = GDN, False = QSA).
    # Qwen4-35B-A3B carries it (its last layer, 40, is attention off the interval); Flash-Next does not.
    recurrent_layers: tuple[bool, ...] | None = None
    # nextn (MTP) blocks stored after the main layers (Qwen4-35B-A3B: 1, blk.40). block_count counts them; the main
    # forward runs n_layer = block_count - nextn_layers (llama.cpp ignores them too: 'unused tensor blk.40...').
    nextn_layers: int = 0

    @classmethod
    def from_gguf(cls, g: GGUFIndex) -> FlashNextConfig:
        m = g.metadata
        arch = m.get("general.architecture")
        if arch != ARCH:
            raise ValueError(f"not a Flash-Next GGUF: general.architecture is {arch!r}, expected {ARCH!r}")

        def k(name):
            return m[f"{ARCH}.{name}"]

        return cls(
            n_layer=k("block_count") - int(m.get(f"{ARCH}.nextn_predict_layers") or 0), n_embd=k("embedding_length"), n_head=k("attention.head_count"),
            n_head_kv=k("attention.head_count_kv"), head_dim=k("attention.key_length"),
            n_rot=k("rope.dimension_count"), rope_base=float(k("rope.freq_base")),
            rms_eps=float(k("attention.layer_norm_rms_epsilon")), n_expert=k("expert_count"),
            n_expert_used=k("expert_used_count"), n_ff=k("expert_feed_forward_length"),
            n_ff_shared=k("expert_shared_feed_forward_length"), full_attention_interval=k("full_attention_interval"),
            ssm_conv_kernel=k("ssm.conv_kernel"), ssm_state=k("ssm.state_size"), ssm_groups=k("ssm.group_count"),
            ssm_heads=k("ssm.time_step_rank"), ssm_inner=k("ssm.inner_size"), hc=k("hyper_connection.count"),
            hc_lr=k("hyper_connection.low_rank"), idx_n_head=k("attention.indexer.head_count"),
            idx_dim=k("attention.indexer.key_length"), idx_top_k=k("attention.indexer.top_k"),
            compress_ratios=tuple(k("attention.compress_ratios")), ple_layers=tuple(k("ple.layers")),
            ple_dim=k("embedding_length_per_layer_input"),
            ple_consts=tuple(int(x) for x in k("ple.layer_multipliers") + k("ple.head_vocab_sizes")
                             + k("ple.head_offsets") + [k("ple.eos_token_id")]),
            context_length=k("context_length"),
            vocab=int(g.info("token_embd.weight").shape[1]),
            recurrent_layers=(None if m.get(f"{ARCH}.attention.recurrent_layers") is None
                              else tuple(bool(x) for x in k("attention.recurrent_layers"))),
            nextn_layers=int(m.get(f"{ARCH}.nextn_predict_layers") or 0))

    def is_attention(self, layer: int) -> bool:
        """QSA attention or GDN, per layer. The GGUF's own mask decides when it has one (Qwen4-35B-A3B: its last
        layer, 40, is attention although it is off the interval); otherwise every full_attention_interval-th layer is
        attention (Flash-Next). 12-08: a hard-coded `or layer == 40` made Flash-Next's GDN layer 40 look for indexer
        weights (KeyError blk.40.indexer.k_proj.weight)."""
        if self.recurrent_layers is not None:
            if len(self.recurrent_layers) != self.n_layer + self.nextn_layers:
                raise ValueError(f"recurrent_layers has {len(self.recurrent_layers)} entries, the model has "
                                 f"{self.n_layer} layers + {self.nextn_layers} nextn")
            return not self.recurrent_layers[layer]
        return (layer + 1) % self.full_attention_interval == 0


def _is_expert(name: str) -> bool:
    return name.startswith("blk.") and name.split(".", 2)[2].split(".")[0] in (
        "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")


@dataclasses.dataclass
class ExpertArena:
    """One layer's routed experts: `data` [n_expert, blob] uint8 in the native blob layout."""
    layer: int
    gu_type: int
    d_type: int
    blob: int
    up_off: int
    down_off: int
    data: torch.Tensor


class FlashNextGGUF:
    def __init__(self, path: str | Path):
        self.g = GGUFIndex(path)
        self.config = FlashNextConfig.from_gguf(self.g)

    def dense_names(self) -> list[str]:
        """Every tensor the model keeps whole: all but the routed experts and the PLE table."""
        return [n for n in self.g.tensors if not _is_expert(n) and n != "per_layer_token_embd.weight"]

    def dense_bytes(self) -> int:
        return sum(self.g.info(n).nbytes for n in self.dense_names())

    def tensor(self, name: str) -> torch.Tensor:
        """Zero-copy view: typed for F32/F16/BF16, raw uint8 blocks [rows, row_bytes] for quantized types."""
        t = self.g.info(name)
        if t.type_name in ("F32", "F16", "BF16", "I8", "I32"):
            return self.g.typed(name)
        rows = int(np.prod(t.shape[1:], dtype=np.int64)) if len(t.shape) > 1 else 1
        return self.g.raw(name).view(rows, -1)

    def expert_layout(self, layer: int) -> tuple[int, int, int, int, int]:
        """(gu_type, d_type, blob, up_off, down_off) of a layer, from the GGUF stacks."""
        p = f"blk.{layer}.ffn_"
        gate, up, down = (self.g.info(p + s + "_exps.weight") for s in ("gate", "up", "down"))
        if gate.type_id != up.type_id:
            raise ValueError(f"layer {layer}: gate {gate.type_name} and up {up.type_name} differ")
        n_exp = gate.shape[2]
        gu, d = gate.nbytes // n_exp, down.nbytes // n_exp
        return gate.type_id, down.type_id, 2 * gu + d, gu, 2 * gu

    def expert_arena(self, layer: int, experts: list[int] | None = None, pin: bool = True) -> ExpertArena:
        """The layer's experts (all, or `experts` in that order) copied from the three stacks into blob layout."""
        gu_type, d_type, blob, up_off, down_off = self.expert_layout(layer)
        ids = list(range(self.config.n_expert)) if experts is None else list(experts)
        data = torch.empty((len(ids), blob), dtype=torch.uint8, pin_memory=pin, device="cpu")
        p = f"blk.{layer}.ffn_"
        for role, off, n in (("gate", 0, up_off), ("up", up_off, up_off), ("down", down_off, blob - down_off)):
            stack = self.g.raw(p + role + "_exps.weight").view(self.config.n_expert, n)
            if experts is None:
                data[:, off:off + n].copy_(stack)
            else:
                data[:, off:off + n].copy_(stack[torch.tensor(ids, device="cpu")])
        return ExpertArena(layer, gu_type, d_type, blob, up_off, down_off, data)

    def ple_prefetch(self) -> None:
        """Read the PLE table into the page cache in a background thread (tetnic 2026-12-09). A prompt gathers 16 rows
        per token at random from this ~10-30 GiB memory map: cold, every row is a page fault on the disk (Qwen4-35B,
        4096 tokens: 1-2.5 s of a 1.7 s prefill). posix_fadvise(WILLNEED) in 256 MiB slices; reads only, nothing pinned.
        Knob VLLM_STRATA_PLE_PREFETCH=0 turns it off."""
        import threading  # noqa: PLC0415

        t = self.g.info("per_layer_token_embd.weight")
        path, off, n = self.g.paths[t.shard], t.offset, t.nbytes

        def run():
            step = 256 << 20
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    for o in range(off, off + n, step):
                        os.posix_fadvise(fd, o, min(step, off + n - o), os.POSIX_FADV_WILLNEED)
                finally:
                    os.close(fd)
            except OSError as e:
                print(f"[strata] PLE prefetch skipped: {e}", flush=True)

        threading.Thread(target=run, name="strata-ple-prefetch", daemon=True).start()

    def ple_table(self) -> tuple[int, np.ndarray]:
        """(PleFormat index, rows [n_rows, row_bytes] uint8 memory map) of the PLE table."""
        t = self.g.info("per_layer_token_embd.weight")
        if t.type_name not in PLE_FORMATS:
            raise ValueError(f"PLE table type {t.type_name} is not one of {PLE_FORMATS}")
        m = self.g._map(t.shard)
        rows = t.shape[1]
        return PLE_FORMATS.index(t.type_name), np.ndarray((rows, t.nbytes // rows), np.uint8, m, t.offset)

# SPDX-License-Identifier: Apache-2.0
"""GDN spec decode without per-draft state slots (``--gdn-recover-state``).

Rewritten from the intent of vLLM's KDA RecoverSSM. Verify reads the committed
state from the running block and writes no state; the window's recurrent
inputs are kept here. After sampling, the V2 runner's RecoverSSMState calls
``GDNRecoverMetadata.commit_recoverssm_state`` -> ``commit_group``, which
replays each request's accepted prefix onto its running block and, in align
mode, writes the state at a completed block boundary into the block before
the running one (what postprocess used to copy from a spec slot). Design:
``progress-reports/2026-09-25-gdn-scratch-design.md``.
"""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from vllm.third_party.flash_linear_attention.ops import (
    fused_sigmoid_gating_delta_rule_update,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata


def fused_commit_enabled() -> bool:
    """``VLLM_GDN_FUSED_COMMIT=1``: one launch per KV group for the commit
    (``recover_commit_fused``) instead of one per layer."""
    value = os.environ.get("VLLM_GDN_FUSED_COMMIT", "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"VLLM_GDN_FUSED_COMMIT={value!r}: expected 0 or 1")
    return value == "1"


_FUSED_COMMIT = fused_commit_enabled()


@dataclass
class RecoverWindow:
    """Recurrent inputs of the last verify, one row per spec token."""

    k: torch.Tensor  # [1, rows, k_heads, head_k_dim]
    v: torch.Tensor  # [1, rows, v_heads, head_v_dim]
    a: torch.Tensor  # [rows, v_heads]
    b: torch.Tensor  # [rows, v_heads]

    @classmethod
    def allocate(
        cls,
        rows: int,
        k_heads: int,
        v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        dtype: torch.dtype,
    ) -> "RecoverWindow":
        return cls(
            k=torch.empty(1, rows, k_heads, head_k_dim, dtype=dtype),
            v=torch.empty(1, rows, v_heads, head_v_dim, dtype=dtype),
            a=torch.empty(rows, v_heads, dtype=dtype),
            b=torch.empty(rows, v_heads, dtype=dtype),
        )

    def stash(
        self, k: torch.Tensor, v: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> None:
        n = k.shape[1]
        assert n <= self.k.shape[1], f"{n} spec tokens > window {self.k.shape[1]}"
        self.k[:, :n].copy_(k)
        self.v[:, :n].copy_(v)
        self.a[:n].copy_(a)
        self.b[:n].copy_(b)


def commit_write_table(
    meta: "GDNAttentionMetadata", num_accepted: torch.Tensor, width: int
) -> torch.Tensor:
    """Per spec token: 0 (no write) or the block to write that token's state.

    In align mode a step that completes a block boundary before the running
    block needs the boundary state in the previous block. When the boundary is
    the last accepted token and the running block itself (``src == dest``),
    the final-state write covers it.
    """
    n = meta.num_spec_decodes
    prev = meta.recover_prev_state_indices
    table = torch.zeros(n, width, dtype=torch.int32, device=num_accepted.device)
    if prev is None:
        return table
    bs = meta.recover_block_size
    assert meta.spec_query_start_loc is not None
    running = meta.recover_running_tokens
    qsl = meta.spec_query_start_loc[: n + 1]
    seq_lens = running + (qsl[1:] - qsl[:-1]) - 1
    new_computed = running + num_accepted - 1
    aligned = new_computed // bs * bs
    dest_col = aligned // bs - 1
    start_col = (seq_lens - 1) // bs
    to_prev = (aligned >= running) & (dest_col == start_col - 1)
    bias = (aligned - running).clamp(0, width - 1).to(torch.int64)
    value = torch.where(to_prev, prev, torch.zeros_like(prev)).to(torch.int32)
    table.scatter_(1, bias.unsqueeze(1), value.unsqueeze(1))
    return table


def commit_group(
    meta: "GDNAttentionMetadata",
    layers: tuple[Any, ...],
    num_accepted_by_row: torch.Tensor,
) -> None:
    """Replay each request's accepted prefix onto its running GDN state, for
    every layer of one KV group (they share ``meta``)."""
    n = meta.num_spec_decodes
    assert meta.spec_state_indices_tensor is not None
    assert meta.spec_query_start_loc is not None
    assert meta.recover_batch_rows is not None
    acc = num_accepted_by_row.index_select(0, meta.recover_batch_rows).to(torch.int32)
    width = layers[0].num_spec + 1
    table = commit_write_table(meta, acc, width)
    h0 = meta.spec_state_indices_tensor[:n, 0].contiguous()
    cu = meta.spec_query_start_loc[: n + 1]
    if _FUSED_COMMIT:
        from vllm.model_executor.layers.mamba.gdn.recover_commit_fused import (
            commit_group_fused,
        )

        commit_group_fused(meta, layers, acc, table, h0, cu)
        return
    for layer in layers:
        w = layer._recover_window
        fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            a=w.a,
            b=w.b,
            dt_bias=layer.dt_bias,
            q=w.k,
            k=w.k,
            v=w.v,
            initial_state=layer.kv_cache[1],
            inplace_final_state=True,
            cu_seqlens=cu,
            ssm_state_indices=table,
            h0_state_indices=h0,
            seq_lens=acc,
            final_state_to_h0=True,
            use_qk_l2norm_in_kernel=True,
        )

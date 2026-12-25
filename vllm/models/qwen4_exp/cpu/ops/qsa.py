# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU operators for the Qwen4Exp weight-free QSA path."""

from __future__ import annotations

import math

import torch

from vllm import _cpu_ops as cpu_ops

_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024


def _qsa_indexer_ops_usable(*op_names: str) -> bool:
    """Whether the loaded CPU extension has these ops in a form this CPU runs.

    tetnic 2026-12-23: the AVX2 + FMA tier (csrc/cpu/sgl-kernels/
    qsa_index_avx2.cpp) registers the same op names as the AVX-512 BF16 build;
    that tier names itself through the `qsa_cpu_kernel_isa` op.
    """
    if not all(hasattr(torch.ops._C, name) for name in op_names):
        return False
    if hasattr(torch.ops._C, "qsa_cpu_kernel_isa"):
        return (
            torch.ops._C.qsa_cpu_kernel_isa() == "avx2"
            and torch.cpu._is_avx2_supported()
        )
    return torch.cpu._is_avx512_bf16_supported()


def _compute_visible_blocks(
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    max_blocks: int,
) -> torch.Tensor:
    num_reqs = sequence_lengths.shape[0]
    valid_req = (token_to_req >= 0) & (token_to_req < num_reqs)
    safe_req = token_to_req.clamp(0, max(num_reqs - 1, 0)).to(torch.long)
    req_seq = torch.where(valid_req, sequence_lengths[safe_req], 0)
    vis = torch.minimum(
        (query_positions + 1) // compress_ratio,
        req_seq // compress_ratio,
    ).clamp(min=0, max=max_blocks)
    return torch.where(valid_req, vis, 0).to(torch.int32)


def qsa_select_paged_blocks(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    visible_blocks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score and select top-k compressed block indices `[rows, block_topk]`."""
    if compress_ratio <= 0 or token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be positive and divisible by ratio")
    if (
        k_cache.ndim != 4
        or k_cache.shape[2] != 1
        or k_cache.shape[3] != 128
        or k_cache.stride(3) != 1
        or k_cache.stride(1) != k_cache.shape[3]
        or k_cache.stride(0) < k_cache.shape[1] * k_cache.shape[3]
    ):
        raise ValueError(
            "QSA indexer cache must be contiguous [pages, page_size, 1, 128]"
        )
    if not _qsa_indexer_ops_usable("paged_mqa_logits_cpu", "topk_transform_512_cpu"):
        raise NotImplementedError(
            "CPU QSA indexer selection requires the compiled CPU extension with "
            "the QSA indexer kernels (AVX-512 BF16, or AVX2+FMA)."
        )

    rows = q.shape[0]
    block_topk = token_topk // compress_ratio
    if out is None:
        out = torch.empty((rows, block_topk), dtype=torch.int32, device=q.device)
    elif (
        out.shape != (rows, block_topk)
        or out.dtype != torch.int32
        or out.device != q.device
    ):
        raise ValueError("QSA block-selection output has an invalid shape")
    if not rows:
        return out

    capacity = page_table.shape[1] * k_cache.shape[1]
    max_seq = int(sequence_lengths.max().item()) if sequence_lengths.numel() else 0
    columns = min(capacity, max(0, max_seq // compress_ratio))
    if columns == 0:
        out.fill_(-1)
        return out

    kvcache_2d = k_cache.as_strided(
        (k_cache.shape[0], k_cache.shape[1] * k_cache.shape[3]),
        (k_cache.stride(0), 1),
    )
    all_visible = (
        visible_blocks.contiguous()
        if visible_blocks is not None
        else _compute_visible_blocks(
            token_to_req,
            query_positions,
            sequence_lengths,
            compress_ratio,
            columns,
        )
    )
    req_ids = token_to_req.contiguous()
    score_scale = 1.0 / math.sqrt(q.shape[2])
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        vis_chunk = all_visible[row_slice]
        logits = cpu_ops.paged_mqa_logits_cpu(
            q[row_slice],
            kvcache_2d,
            None,
            vis_chunk,
            page_table,
            k_cache.shape[1],
            columns,
            has_k_scale=False,
            score_scale=score_scale,
            token_to_req=req_ids[row_slice],
        )
        cpu_ops.topk_transform_512_cpu(logits, vis_chunk, None, None, 0, out[row_slice])
    return out


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a CPU QSA cache."""
    # tetnic 2026-12-23: the op is a plain row copy and is registered by the
    # AMX build and by the AVX2 build; its presence is the whole requirement.
    if not hasattr(torch.ops._C, "qsa_store_cache_rows_cpu"):
        raise NotImplementedError(
            "CPU QSA cache stores require a compiled CPU extension with the QSA "
            "kernels (AMX, or AVX2+FMA)."
        )
    cpu_ops.qsa_store_cache_rows_cpu(cache, slot_mapping, rows)


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor | None,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pool completed groups and return compacted `(pooled, first_positions, slots)`."""
    if not _qsa_indexer_ops_usable("qsa_compress_groups_cpu"):
        raise NotImplementedError(
            "CPU QSA compression requires the compiled CPU extension with the QSA "
            "indexer kernels (AVX-512 BF16, or AVX2+FMA)."
        )
    return cpu_ops.qsa_compress_groups_cpu(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio,
        rope_cache,
    )


__all__ = [
    "qsa_compress_groups_with_ratio",
    "qsa_select_paged_blocks",
    "qsa_store_cache_rows",
]

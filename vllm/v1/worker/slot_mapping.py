# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""slot_mapping from block_table + positions.

Intent (not a translation of the Triton kernel):

- ``slot = physical_block * kernel_page + offset``
- Graph pad, non-local DCP tokens, and OOB table columns are ``-1``.
  Reshape must not write those. Never treat an OOB column as physical 0
  (Triton ``other=0`` and ``_C.compute_slot_mapping_kernel_impl`` do).
- Graph pad starts at ``query_start_loc[-1]`` (actual tokens), not
  ``positions.numel()``. CUDA-graph leftover positions stay ``-1``.
- Optional ``idx_mapping``: batch row → table row (gpu worker gather).
  Identity if omitted. Out-of-range idx is ``-1``, not table[0].
- Mamba/GDN ``SlotMappingMode.NONE`` does not call this.
- Hybrid: ``kv_cache_block_size == kernel_page * blocks_per_kv_block``.
  Table stores kernel-block ids (expanded on append).

C++ sidecar is the walk when present. Python is the oracle. Triton in
``block_table.py`` is the GPU kill-switch fallback.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

PAD_SLOT_ID = -1
logger = init_logger(__name__)

_CPP_OP = None
_CPP_TRIED = False


def _cpp_op():
    global _CPP_OP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_OP
    _CPP_TRIED = True
    if os.environ.get("VLLM_SLOT_MAPPING_CPP", "1") == "0":
        _CPP_OP = None
        return None
    try:
        import vllm._slot_mapping_C  # noqa: F401

        _CPP_OP = torch.ops.vllm_slot_mapping.compute_slot_mapping
    except Exception:
        _CPP_OP = None
    return _CPP_OP


def cpp_slot_mapping_available() -> bool:
    return _cpp_op() is not None


def table_row_index(req: int, idx_mapping, table_rows: int) -> int:
    """Batch row → table row. Identity if ``idx_mapping`` is None. OOB → -1."""
    if idx_mapping is None:
        row = req
    else:
        row = int(idx_mapping[req])
    if row < 0 or row >= table_rows:
        return PAD_SLOT_ID
    return row


def slot_for_position(
    pos: int,
    row,
    table_cols: int,
    block_size: int,
    kv_cache_block_size: int,
    blocks_per_kv_block: int,
    cp_world_size: int,
    cp_rank: int,
    cp_interleave: int,
) -> int:
    """One token. ``row`` is indexable by column (list / 1D tensor)."""
    if pos < 0:
        return PAD_SLOT_ID
    virtual_block = kv_cache_block_size * cp_world_size
    virt_idx = pos // virtual_block
    virt_off = pos - virt_idx * virtual_block
    if (virt_off // cp_interleave) % cp_world_size != cp_rank:
        return PAD_SLOT_ID
    local_off = (virt_off // (cp_world_size * cp_interleave)) * cp_interleave + (
        virt_off % cp_interleave
    )
    col = virt_idx * blocks_per_kv_block + local_off // block_size
    if col < 0 or col >= table_cols:
        return PAD_SLOT_ID
    phys = int(row[col])
    return phys * block_size + (local_off % block_size)


def compute_slot_mapping_python(
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    block_size: int,
    kv_cache_block_size: int,
    blocks_per_kv_block: int,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_interleave: int = 1,
    idx_mapping: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU oracle. Writes ``slot_mapping`` in place (CPU tensors)."""
    if block_size <= 0 or kv_cache_block_size <= 0 or blocks_per_kv_block <= 0:
        raise ValueError("page lengths must be > 0")
    if kv_cache_block_size != block_size * blocks_per_kv_block:
        raise ValueError(
            "kv_cache_block_size must equal block_size * blocks_per_kv_block, "
            f"got kv={kv_cache_block_size} kernel={block_size} "
            f"bpk={blocks_per_kv_block}"
        )
    if cp_world_size < 1 or not (0 <= cp_rank < cp_world_size) or cp_interleave <= 0:
        raise ValueError("invalid DCP/CP args")
    qsl = query_start_loc.detach().cpu()
    pos = positions.detach().cpu()
    bt = block_table.detach().cpu()
    idx = None if idx_mapping is None else idx_mapping.detach().cpu()
    if qsl.dtype != torch.int32 or pos.dtype != torch.int64 or bt.dtype != torch.int32:
        raise TypeError("query_start_loc int32, positions int64, block_table int32")
    num_reqs = int(qsl.numel()) - 1
    num_tokens = int(pos.numel())
    max_tokens = int(slot_mapping.numel())
    if num_reqs < 0:
        raise ValueError("query_start_loc length must be num_reqs+1")
    if int(qsl[0].item()) != 0:
        raise ValueError("query_start_loc[0] must be 0")
    actual = int(qsl[-1].item()) if num_reqs > 0 else 0
    if actual < 0 or actual > num_tokens:
        raise ValueError("query_start_loc[-1] must be in [0, num_tokens]")
    if max_tokens < actual:
        raise ValueError("slot_mapping shorter than actual tokens")
    if idx is not None:
        if idx.dim() != 1 or int(idx.numel()) != num_reqs:
            raise ValueError("idx_mapping must be 1D of length num_reqs")
    cols = int(bt.size(1)) if bt.dim() == 2 else 0
    table_rows = int(bt.size(0)) if bt.dim() == 2 else 0
    out_cpu = slot_mapping.detach().cpu()
    for r in range(num_reqs):
        start = int(qsl[r].item())
        end = int(qsl[r + 1].item())
        row_i = table_row_index(r, idx, table_rows)
        if row_i == PAD_SLOT_ID:
            out_cpu[start:end] = PAD_SLOT_ID
            continue
        row = bt[row_i]
        for t in range(start, end):
            p = int(pos[t].item())
            if p < 0:
                raise ValueError(f"position[{t}] is negative: {p}")
            out_cpu[t] = slot_for_position(
                p,
                row,
                cols,
                block_size,
                kv_cache_block_size,
                blocks_per_kv_block,
                cp_world_size,
                cp_rank,
                cp_interleave,
            )
    if max_tokens > actual:
        out_cpu[actual:] = PAD_SLOT_ID
    if slot_mapping.device.type != "cpu":
        slot_mapping.copy_(out_cpu.to(slot_mapping.device))
    else:
        slot_mapping.copy_(out_cpu)
    return slot_mapping


def compute_slot_mapping(
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    block_size: int,
    kv_cache_block_size: int,
    blocks_per_kv_block: int,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_interleave: int = 1,
    idx_mapping: torch.Tensor | None = None,
) -> torch.Tensor:
    """C++ sidecar when present; Python oracle otherwise (CPU)."""
    op = _cpp_op()
    if op is not None:
        op(
            query_start_loc,
            positions,
            block_table,
            slot_mapping,
            int(block_size),
            int(kv_cache_block_size),
            int(blocks_per_kv_block),
            int(cp_world_size),
            int(cp_rank),
            int(cp_interleave),
            idx_mapping,
        )
        if os.environ.get("VLLM_SLOT_MAPPING_CHECK", "0") == "1":
            # GPU `.cpu()` syncs the decode stream every group every step.
            # Cycle 49: CHECK-on 173 vs CHECK-off 192 tok/s on the code meter.
            # Leftover tests still dual-run. Hunt: VLLM_SLOT_MAPPING_CHECK_GPU=1.
            sync_gpu = (
                slot_mapping.device.type == "cpu"
                or os.environ.get("VLLM_SLOT_MAPPING_CHECK_GPU", "0") == "1"
            )
            if sync_gpu:
                ref = torch.empty_like(slot_mapping, device="cpu")
                compute_slot_mapping_python(
                    query_start_loc,
                    positions,
                    block_table,
                    ref,
                    block_size=block_size,
                    kv_cache_block_size=kv_cache_block_size,
                    blocks_per_kv_block=blocks_per_kv_block,
                    cp_world_size=cp_world_size,
                    cp_rank=cp_rank,
                    cp_interleave=cp_interleave,
                    idx_mapping=idx_mapping,
                )
                got = slot_mapping.detach().cpu()
                if not torch.equal(got, ref):
                    raise RuntimeError(
                        "C++ slot_mapping diverged from Python oracle: "
                        f"cpp={got.tolist()} py={ref.tolist()}"
                    )
            else:
                logger.info_once(
                    "VLLM_SLOT_MAPPING_CHECK skips GPU D2H every step. "
                    "Leftover tests dual-run. Set VLLM_SLOT_MAPPING_CHECK_GPU=1 "
                    "to sync."
                )
        return slot_mapping
    if slot_mapping.device.type != "cpu":
        raise RuntimeError(
            "C++ slot_mapping sidecar missing; GPU fallback is Triton "
            "in block_table.py, not this Python oracle"
        )
    return compute_slot_mapping_python(
        query_start_loc,
        positions,
        block_table,
        slot_mapping,
        block_size=block_size,
        kv_cache_block_size=kv_cache_block_size,
        blocks_per_kv_block=blocks_per_kv_block,
        cp_world_size=cp_world_size,
        cp_rank=cp_rank,
        cp_interleave=cp_interleave,
        idx_mapping=idx_mapping,
    )

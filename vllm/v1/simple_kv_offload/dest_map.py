# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU→GPU dest placement for SimpleCPUOffload loads.

Intent (not a 1Cat scheduler port):

- First-fresh per group is ``computed_tokens // group_page``.
- Prefix ``dest[0:first_fresh)`` is already local GPU. Never DMA into it.
- Null blocks (mamba / sliding-window pad) are skipped, not loaded.
- A dest index past the GPU table is a bug, not a wrap.

Hybrid Qwen3.5 may use different page lengths per group (attention vs
mamba). Lab-main currently forces attention page == mamba page (1568);
the walk still uses the per-group page so a later 16-vs-1568 split is
not a silent dest[0] hit.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

_CPP_OP = None
_CPP_TRIED = False


def _cpp_op():
    """Load the lab sidecar. Missing .so → Python walk (production 1.5.0)."""
    global _CPP_OP, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_OP
    _CPP_TRIED = True
    if os.environ.get("VLLM_KV_OFFLOAD_CPP_DEST_MAP", "1") == "0":
        _CPP_OP = None
        return None
    try:
        import torch

        import vllm._kv_offload_dest_C  # noqa: F401

        _CPP_OP = torch.ops.vllm_kv_offload.map_external_hits_to_dest
    except Exception:
        _CPP_OP = None
    return _CPP_OP


def cpp_dest_map_available() -> bool:
    return _cpp_op() is not None


def _pack_groups(
    group_block_sizes: Sequence[int],
    block_ids_by_group: Sequence[Sequence[int]],
    cpu_hit_blocks: Sequence[Sequence[Any]],
):
    import torch

    pages: list[int] = []
    gpu_off = [0]
    gpu_flat: list[int] = []
    cpu_off = [0]
    cpu_flat: list[int] = []
    null_flat: list[int] = []
    for g, page in enumerate(group_block_sizes):
        pages.append(int(page))
        gpu_flat.extend(int(x) for x in block_ids_by_group[g])
        gpu_off.append(len(gpu_flat))
        for blk in cpu_hit_blocks[g]:
            cpu_flat.append(int(blk.block_id))
            null_flat.append(1 if blk.is_null else 0)
        cpu_off.append(len(cpu_flat))
    i64 = torch.int64
    return (
        torch.tensor(pages, dtype=i64),
        torch.tensor(gpu_off, dtype=i64),
        torch.tensor(gpu_flat, dtype=i64),
        torch.tensor(cpu_off, dtype=i64),
        torch.tensor(cpu_flat, dtype=i64),
        torch.tensor(null_flat, dtype=torch.uint8),
    )


def map_external_hits_to_dest_python(
    num_computed_tokens: int,
    group_block_sizes: Sequence[int],
    block_ids_by_group: Sequence[Sequence[int]],
    cpu_hit_blocks: Sequence[Sequence[Any]],
) -> tuple[list[int], list[int], list[Any]]:
    """Map CPU hit pages onto GPU dest pages starting at first-fresh.

    Returns ``(gpu_block_ids, cpu_block_ids, cpu_blocks_to_touch)``.
    """
    if len(group_block_sizes) != len(block_ids_by_group):
        raise ValueError(
            "group_block_sizes and block_ids_by_group length mismatch: "
            f"{len(group_block_sizes)} vs {len(block_ids_by_group)}"
        )
    if len(cpu_hit_blocks) != len(block_ids_by_group):
        raise ValueError(
            "cpu_hit_blocks and block_ids_by_group length mismatch: "
            f"{len(cpu_hit_blocks)} vs {len(block_ids_by_group)}"
        )

    gpu_block_ids: list[int] = []
    cpu_block_ids: list[int] = []
    cpu_blocks_to_touch: list[Any] = []

    for g, cpu_blocks_g in enumerate(cpu_hit_blocks):
        if not cpu_blocks_g:
            continue
        g_block_size = group_block_sizes[g]
        if g_block_size <= 0:
            raise ValueError(f"group {g} page length must be > 0, got {g_block_size}")
        first_fresh = num_computed_tokens // g_block_size
        group_gpu_ids = block_ids_by_group[g]
        n_gpu = len(group_gpu_ids)
        for i, cpu_blk in enumerate(cpu_blocks_g):
            if cpu_blk.is_null:
                continue
            dest = first_fresh + i
            if dest >= n_gpu:
                raise IndexError(
                    "CPU load dest past GPU table: "
                    f"group={g} dest={dest} table_len={n_gpu} "
                    f"first_fresh={first_fresh} page={g_block_size} "
                    f"computed={num_computed_tokens}"
                )
            gpu_block_ids.append(group_gpu_ids[dest])
            cpu_block_ids.append(cpu_blk.block_id)
            cpu_blocks_to_touch.append(cpu_blk)
    return gpu_block_ids, cpu_block_ids, cpu_blocks_to_touch


def map_external_hits_to_dest(
    num_computed_tokens: int,
    group_block_sizes: Sequence[int],
    block_ids_by_group: Sequence[Sequence[int]],
    cpu_hit_blocks: Sequence[Sequence[Any]],
) -> tuple[list[int], list[int], list[Any]]:
    """Map CPU hit pages onto GPU dest pages starting at first-fresh.

    C++ sidecar is the walk when present. Python is the oracle / fallback.
    Touch objects stay Python (BlockPool pins).
    """
    if len(group_block_sizes) != len(block_ids_by_group):
        raise ValueError(
            "group_block_sizes and block_ids_by_group length mismatch: "
            f"{len(group_block_sizes)} vs {len(block_ids_by_group)}"
        )
    if len(cpu_hit_blocks) != len(block_ids_by_group):
        raise ValueError(
            "cpu_hit_blocks and block_ids_by_group length mismatch: "
            f"{len(cpu_hit_blocks)} vs {len(block_ids_by_group)}"
        )

    op = _cpp_op()
    if op is None:
        return map_external_hits_to_dest_python(
            num_computed_tokens,
            group_block_sizes,
            block_ids_by_group,
            cpu_hit_blocks,
        )

    pages, gpu_off, gpu_table, cpu_off, cpu_ids, cpu_null = _pack_groups(
        group_block_sizes, block_ids_by_group, cpu_hit_blocks
    )
    try:
        gpu_t, cpu_t = op(
            int(num_computed_tokens),
            pages,
            gpu_off,
            gpu_table,
            cpu_off,
            cpu_ids,
            cpu_null,
        )
    except RuntimeError as e:
        msg = str(e)
        if "CPU load dest past GPU table" in msg:
            raise IndexError(msg) from e
        raise

    gpu_block_ids = [int(x) for x in gpu_t.tolist()]
    cpu_block_ids = [int(x) for x in cpu_t.tolist()]
    touch = [
        blk
        for group in cpu_hit_blocks
        for blk in group
        if not blk.is_null
    ]
    if os.environ.get("VLLM_KV_OFFLOAD_DEST_MAP_CHECK", "0") == "1":
        py_gpu, py_cpu, _ = map_external_hits_to_dest_python(
            num_computed_tokens,
            group_block_sizes,
            block_ids_by_group,
            cpu_hit_blocks,
        )
        if py_gpu != gpu_block_ids or py_cpu != cpu_block_ids:
            raise RuntimeError(
                "C++ dest map diverged from Python oracle: "
                f"cpp gpu={gpu_block_ids} cpu={cpu_block_ids} "
                f"py gpu={py_gpu} cpu={py_cpu}"
            )
    return gpu_block_ids, cpu_block_ids, touch

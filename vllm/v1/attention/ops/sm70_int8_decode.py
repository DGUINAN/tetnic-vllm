# SPDX-License-Identifier: Apache-2.0
"""SM70 tensor-core decode / spec-verify attention over the INT8 per-token-head
KV cache (tetnic). Source: ``csrc/sm70_int8_decode/int8_decode.cu``.

Built on first use with ``torch.utils.cpp_extension.load`` into the tree's
``build/sm70_int8_decode`` (lab and production trees each build their own).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

MAX_QUERY_LEN = 8
GQA_GROUP = 6
HEAD_SIZE = 256
MAX_PARTS_CAP = 256

_ROOT = Path(__file__).resolve().parents[4]
_ext = None
_scratch: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _load():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        gxx = os.path.expanduser("~/install/gcc14-bin/g++")
        build = _ROOT / "build" / "sm70_int8_decode"
        build.mkdir(parents=True, exist_ok=True)
        _ext = load(
            name="tetnic_sm70_int8_decode",
            sources=[str(_ROOT / "csrc" / "sm70_int8_decode" / "int8_decode.cu")],
            build_directory=str(build),
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70",
                               "-ccbin", gxx, "-std=c++20"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _ext


def supported(num_heads: int, num_kv_heads: int, head_size: int) -> bool:
    return head_size == HEAD_SIZE and num_heads == num_kv_heads * GQA_GROUP


def _get_scratch(device: torch.device, rows: int, max_parts: int):
    """Partition scratch for ``rows`` = tokens * q heads. Grows only outside
    graph capture; capture sizes are allocated by warm-up calls first."""
    cur = _scratch.get(device)
    need = rows * max_parts
    if cur is None or cur[1].numel() < need:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sm70 int8 decode scratch must grow before capture")
        cur = (
            torch.empty(need * HEAD_SIZE, dtype=torch.float32, device=device),
            torch.empty(need, dtype=torch.float32, device=device),
            torch.empty(need, dtype=torch.float32, device=device),
        )
        _scratch[device] = cur
    return cur


def default_max_parts(device: torch.device, num_kv_heads: int,
                      num_seqs: int) -> int:
    """Partitions per (sequence, kv head) so a long-context launch fills the
    SMs in whole waves (fixed per batch shape: CUDA-graph safe)."""
    waves = int(os.environ.get("VLLM_SM70_INT8_DECODE_WAVES", "1"))
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(MAX_PARTS_CAP, sms * waves // max(1, num_kv_heads * num_seqs)))


def reserve(device: torch.device, max_tokens: int, num_heads: int,
            max_parts: int) -> None:
    _get_scratch(device, max_tokens * num_heads, max_parts)


def int8_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    max_parts: int | None = None,
    min_part: int = 256,
) -> torch.Tensor:
    """Attention for batches whose every request has <= 8 query tokens.

    query/out [T, Hq, 256] fp16; key_cache/value_cache int8 views
    [blocks, block_size, Hkv, 260+] with the fp32 scale at byte 256 of each row.
    """
    ext = _load()
    if max_parts is None:
        max_parts = default_max_parts(query.device, key_cache.shape[2],
                                      query_start_loc.shape[0] - 1)
    part_o, part_m, part_l = _get_scratch(
        query.device, query.shape[0] * query.shape[1], max_parts)
    ext.int8_verify(query, key_cache, value_cache, block_table, seq_lens,
                    query_start_loc, out, part_o, part_m, part_l,
                    softmax_scale, max_parts, min_part)
    return out


_EMPTY: dict[torch.device, torch.Tensor] = {}


def int4z_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    zones,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    max_parts: int | None = None,
    min_part: int = 256,
) -> torch.Tensor:
    """INT4 per-token-head KV (+ KV zones' INT8 shadow pages when ``zones`` is a
    ZoneShadow) on the same tensor-core kernel, for batches whose every request
    has <= 8 query tokens. The cache holds K/V after the unnormalized RHT (norm
    sqrt(D)); Q is rotated with the orthonormal RHT, so scores carry sqrt(D) and
    the output too (2026-11-07, KV zones on one V100)."""
    from vllm.v1.attention.backends.flash_attn_v100_int4 import (
        rotate_query,
        unrotate_output_,
    )

    ext = _load()
    if max_parts is None:
        max_parts = default_max_parts(query.device, key_cache.shape[2],
                                      query_start_loc.shape[0] - 1)
    rows = query.shape[0] * query.shape[1]
    part_o, part_m, part_l = _get_scratch(query.device, rows, max_parts)
    norm = float(HEAD_SIZE) ** 0.5
    q_rot = rotate_query(query)
    out_rot = torch.empty_like(q_rot)
    if zones is None:
        e = _EMPTY.get(query.device)
        if e is None:
            e = _EMPTY[query.device] = torch.empty(0, dtype=torch.int32, device=query.device)
        args = (e, e, e, e, e, 0, 0)
    else:
        args = (zones.shadow_of, zones.shk, zones.shv, zones.shks, zones.shvs,
                int(zones.sink), int(zones.recent))
    ext.int4z_verify(q_rot, key_cache, value_cache, k_scale_cache, v_scale_cache, *args,
                     block_table, seq_lens, query_start_loc, out_rot, part_o, part_m,
                     part_l, softmax_scale / norm, max_parts, min_part)
    out_rot.div_(norm)
    out.copy_(unrotate_output_(out_rot))
    return out

# SPDX-License-Identifier: Apache-2.0
"""SM70 tensor-core decode / spec-verify attention over an fp16 or INT8
per-token-head paged KV cache, with optional sliding window and non-causal
masking (tetnic). First user: the DFlash2 draft model's layers under
TRITON_ATTN. Source:
``csrc/sm70_fp16_decode/fp16_decode.cu``.

Built on first use with ``torch.utils.cpp_extension.load`` into the tree's
``build/sm70_fp16_decode`` (lab and production trees each build their own).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

MAX_QUERY_LEN = 8
MAX_PARTS_CAP = 256
# (head size, GQA group) per cache kind.
_SUPPORTED_FP16 = {(128, 4), (128, 8), (128, 16), (256, 6)}
_SUPPORTED_INT8 = {(128, 4), (128, 8), (128, 16)}

_ROOT = Path(__file__).resolve().parents[4]
_ext = None
_scratch: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _load():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        gxx = os.path.expanduser("~/install/gcc14-bin/g++")
        build = _ROOT / "build" / "sm70_fp16_decode"
        build.mkdir(parents=True, exist_ok=True)
        _ext = load(
            name="tetnic_sm70_fp16_decode",
            sources=[str(_ROOT / "csrc" / "sm70_fp16_decode" / "fp16_decode.cu")],
            build_directory=str(build),
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70",
                               "-ccbin", gxx, "-std=c++20"],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _ext


def supported(num_heads: int, num_kv_heads: int, head_size: int, int8: bool) -> bool:
    table = _SUPPORTED_INT8 if int8 else _SUPPORTED_FP16
    return (num_heads % num_kv_heads == 0
            and (head_size, num_heads // num_kv_heads) in table)


def _get_scratch(device: torch.device, rows: int, max_parts: int, head_size: int):
    """Partition scratch for ``rows`` = tokens * q heads. Grows only outside
    graph capture; capture sizes are reserved by the backend first."""
    cur = _scratch.get(device)
    need = rows * max_parts
    if cur is None or cur[1].numel() < need or cur[0].numel() < need * head_size:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sm70 fp16 decode scratch must grow before capture")
        cur = (
            torch.empty(need * head_size, dtype=torch.float32, device=device),
            torch.empty(need, dtype=torch.float32, device=device),
            torch.empty(need, dtype=torch.float32, device=device),
        )
        _scratch[device] = cur
    return cur


def default_max_parts(device: torch.device, num_kv_heads: int, num_seqs: int) -> int:
    """Partitions per (sequence, kv head) so a launch fills the SMs in whole
    waves (fixed per batch shape: CUDA-graph safe)."""
    waves = int(os.environ.get("VLLM_SM70_FP16_DECODE_WAVES", "1"))
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(MAX_PARTS_CAP, sms * waves // max(1, num_kv_heads * num_seqs)))


def reserve(device: torch.device, max_tokens: int, num_heads: int, max_parts: int,
            head_size: int) -> None:
    _get_scratch(device, max_tokens * num_heads, max_parts, head_size)


def fp16_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
    window: int = 0,
    causal: bool = True,
    max_parts: int | None = None,
    min_part: int = 128,
) -> torch.Tensor:
    """Attention for batches whose every request has <= 8 query tokens.

    query/out [T, Hq, D] fp16; key_cache/value_cache fp16 [blocks, block_size,
    Hkv, D], or INT8 per-token-head views [blocks, block_size, Hkv, >= D+4]
    with the fp32 scale at byte D of each row. ``window`` = keys with |q_pos - k_pos| < window are visible
    (<= 0: no window); ``causal`` additionally hides keys after the query.
    """
    ext = _load()
    if max_parts is None:
        kv_heads = key_cache.shape[2]
        # A group of 16 query heads runs as two CTAs per KV head.
        ctas = kv_heads * (2 if query.shape[1] // kv_heads == 16 else 1)
        max_parts = default_max_parts(query.device, ctas, query_start_loc.shape[0] - 1)
    part_o, part_m, part_l = _get_scratch(
        query.device, query.shape[0] * query.shape[1], max_parts, query.shape[2])
    ext.fp16_verify(query, key_cache, value_cache, block_table, seq_lens,
                    query_start_loc, out, part_o, part_m, part_l, softmax_scale,
                    max_parts, min_part, window, causal)
    return out

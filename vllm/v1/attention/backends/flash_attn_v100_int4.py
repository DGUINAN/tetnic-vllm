# SPDX-License-Identifier: Apache-2.0
"""INT4 per-token-head KV on FLASH_ATTN_V100 (tetnic, SM70).

The cache format, the write kernel and the small-query (decode, spec verify)
read kernel are vLLM's ``int4_per_token_head`` Triton ops, used as-is. Triton
has no tensor-core code on SM70, so its prefill attention is 3.5-6x slower
than FA-V100. Prefill here expands the INT4 pages into the FP16 bridge
workspace the FP8 path already uses and runs tetnic's dense SM70 prefill
kernel on it.

The cache holds ``quant(H D1 x)`` (randomized Hadamard rotation, norm
``sqrt(b)``). Dividing K, V and the rotated query by ``sqrt(b)`` makes the
rotation orthonormal, so scores and softmax scale are unchanged and the
output only needs the inverse rotation.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import largest_power_of_2_divisor
from vllm.v1.attention.ops.int4_per_token_head import (
    _HADAMARD_FP16_MIN_ROWS,
    _get_hadamard_matrix,
    _get_rht_signs,
)

_rht_matrices: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _orthonormal_rht(d: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(forward, inverse) matrices: ``x @ fwd == single_rht(x) / sqrt(b)`` and
    ``y @ inv == single_rht(y, inverse=True) / sqrt(b)`` for row vectors."""
    key = (d, str(device))
    mats = _rht_matrices.get(key)
    if mats is None:
        b = largest_power_of_2_divisor(d)
        h = _get_hadamard_matrix(b, torch.float32, device)
        if b < d:
            h = torch.block_diag(*([h] * (d // b)))
        signs = _get_rht_signs(d, 0, device).to(torch.float32)
        norm = float(b) ** 0.5
        fwd = (signs[:, None] * h) / norm
        inv = (h * signs[None, :]) / norm
        mats = (fwd.contiguous(), inv.contiguous())
        _rht_matrices[key] = mats
    return mats


def _fp16_rht(x: torch.Tensor) -> bool:
    # Prefill-sized fp16 rows: HMMA GEMM with fp32 accumulation; used only when
    # the matrix (+-1/sqrt(b)) is exact in fp16 (b = 256 -> 1/16). Same knob as
    # int4_per_token_head._HADAMARD_FP16_MIN_ROWS.
    return (
        _HADAMARD_FP16_MIN_ROWS > 0
        and x.dtype == torch.float16
        and x.numel() // x.shape[-1] >= _HADAMARD_FP16_MIN_ROWS
        and not torch.compiler.is_compiling()
    )


def _rht16(m: torch.Tensor) -> torch.Tensor | None:
    key = (m.data_ptr(), "fp16")
    if key not in _rht_fp16:
        h = m.to(torch.float16)
        _rht_fp16[key] = h if torch.equal(h.float(), m) else None
    return _rht_fp16[key]


_rht_fp16: dict[tuple[int, str], torch.Tensor | None] = {}


def rotate_query(query: torch.Tensor) -> torch.Tensor:
    fwd, _ = _orthonormal_rht(query.shape[-1], query.device)
    if _fp16_rht(query) and (h := _rht16(fwd)) is not None:
        return torch.matmul(query, h)
    return (query.float() @ fwd).to(query.dtype)


def unrotate_output_(out: torch.Tensor) -> torch.Tensor:
    _, inv = _orthonormal_rht(out.shape[-1], out.device)
    if _fp16_rht(out) and (h := _rht16(inv)) is not None:
        out.copy_(torch.matmul(out, h))
        return out
    out.copy_((out.float() @ inv).to(out.dtype))
    return out


@triton.jit
def _int4_pages_to_fp16_kernel(
    kc_ptr,
    vc_ptr,
    ks_ptr,
    vs_ptr,
    pages_ptr,
    seq_len_ptr,
    ko_ptr,
    vo_ptr,
    stride_kc_blk: tl.int64,
    stride_kc_slot: tl.int64,
    stride_kc_head: tl.int64,
    stride_vc_blk: tl.int64,
    stride_vc_slot: tl.int64,
    stride_vc_head: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    stride_o_tok: tl.int64,
    stride_o_head: tl.int64,
    out_scale,
    block_size: tl.constexpr,
    HALF: tl.constexpr,
    shadow_of_ptr=None,
    shk_ptr=None,
    shv_ptr=None,
    shks_ptr=None,
    shvs_ptr=None,
    stride_sh_blk: tl.int64 = 0,
    stride_sh_slot: tl.int64 = 0,
    stride_sh_head: tl.int64 = 0,
    stride_shs_blk: tl.int64 = 0,
    stride_shs_slot: tl.int64 = 0,
    zone_sink: tl.int32 = 0,
    zone_recent: tl.int32 = 0,
    zone_tok0: tl.int32 = 0,
    zone_len: tl.int32 = 0,
    ZONES: tl.constexpr = False,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    seq_len = tl.load(seq_len_ptr)
    if tok >= seq_len:
        return
    page = tl.load(pages_ptr + tok // block_size).to(tl.int64)
    slot = tok % block_size
    offs = tl.arange(0, HALF)
    if ZONES:
        sh = tl.load(shadow_of_ptr + page).to(tl.int64)
        # window in absolute positions (segmented prefill passes its offset + full length)
        abs_tok = tok + zone_tok0
        full = tl.where(zone_len > 0, zone_len, seq_len)
        if (sh >= 0) & ((abs_tok < zone_sink) | (abs_tok >= full - zone_recent)):
            full8 = tl.arange(0, 2 * HALF)
            base = sh * stride_sh_blk + slot * stride_sh_slot + head * stride_sh_head
            s_off = sh * stride_shs_blk + slot * stride_shs_slot + head
            k8 = tl.load(shk_ptr + base + full8).to(tl.float32)
            v8 = tl.load(shv_ptr + base + full8).to(tl.float32)
            k8 = k8 * (tl.load(shks_ptr + s_off) * out_scale)
            v8 = v8 * (tl.load(shvs_ptr + s_off) * out_scale)
            o8 = tok * stride_o_tok + head * stride_o_head + full8
            tl.store(ko_ptr + o8, k8.to(tl.float16))
            tl.store(vo_ptr + o8, v8.to(tl.float16))
            return

    kb = tl.load(
        kc_ptr + page * stride_kc_blk + slot * stride_kc_slot
        + head * stride_kc_head + offs
    )
    ks_bits = tl.load(
        ks_ptr + page * stride_ks_blk + slot * stride_ks_slot + head * stride_ks_head
    ).to(tl.int32, bitcast=True)
    k_zp = (ks_bits & 0xF).to(tl.float32)
    k_s = (ks_bits & -16).to(tl.float32, bitcast=True) * out_scale
    k_lo = ((kb & 0xF).to(tl.float32) - k_zp) * k_s
    k_hi = (((kb >> 4) & 0xF).to(tl.float32) - k_zp) * k_s
    k = tl.interleave(k_lo, k_hi).to(tl.float16)

    vb = tl.load(
        vc_ptr + page * stride_vc_blk + slot * stride_vc_slot
        + head * stride_vc_head + offs
    )
    vs_bits = tl.load(
        vs_ptr + page * stride_vs_blk + slot * stride_vs_slot + head * stride_vs_head
    ).to(tl.int32, bitcast=True)
    v_zp = (vs_bits & 0xF).to(tl.float32)
    v_s = (vs_bits & -16).to(tl.float32, bitcast=True) * out_scale
    v_lo = ((vb & 0xF).to(tl.float32) - v_zp) * v_s
    v_hi = (((vb >> 4) & 0xF).to(tl.float32) - v_zp) * v_s
    v = tl.interleave(v_lo, v_hi).to(tl.float16)

    full = tl.arange(0, 2 * HALF)
    o_off = tok * stride_o_tok + head * stride_o_head + full
    tl.store(ko_ptr + o_off, k)
    tl.store(vo_ptr + o_off, v)


def make_int4_bridge_convert(
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
    zones=None,
):
    """A bridge ``convert_op`` with the FP8 op's signature: expand tokens
    ``[0, seq_lens[0])`` of the pages in ``block_table`` into
    ``key_out``/``value_out`` (FP16, flattened ``[token, head, dim]``),
    divided by ``sqrt(b)`` (orthonormal rotation)."""

    def convert(key_cache, value_cache, block_table, seq_lens, key_out, value_out,
                k_scale=None, v_scale=None, tok0=0, full_len=None):
        del k_scale, v_scale
        block_size = int(key_cache.shape[1])
        num_kv_heads = int(key_cache.shape[2])
        half = int(key_out.shape[-1]) // 2
        zargs = {}
        if zones is not None:
            zargs = zones.read_args()
            zargs.update(zone_tok0=int(tok0), zone_len=int(full_len or 0))
        ko = key_out.flatten(0, 1)
        vo = value_out.flatten(0, 1)
        num_tokens = min(int(block_table.shape[1]) * block_size, int(ko.shape[0]))
        out_scale = 1.0 / float(largest_power_of_2_divisor(2 * half)) ** 0.5
        _int4_pages_to_fp16_kernel[(num_tokens, num_kv_heads)](
            key_cache, value_cache, k_scale_cache, v_scale_cache,
            block_table, seq_lens, ko, vo,
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
            k_scale_cache.stride(0), k_scale_cache.stride(1), k_scale_cache.stride(2),
            v_scale_cache.stride(0), v_scale_cache.stride(1), v_scale_cache.stride(2),
            ko.stride(0), ko.stride(1),
            out_scale,
            block_size=block_size,
            HALF=half,
            num_warps=2,
            **zargs,
        )

    convert.zone_aware = zones is not None
    return convert


# INT8 per-token-head (2026-10-26): vLLM stores symmetric int8 codes with one
# float32 scale per (token, head) and no rotation, so the bridge is code * scale
# and the query/output need no transform.
@triton.jit
def _int8_pages_to_fp16_kernel(
    kc_ptr,
    vc_ptr,
    ks_ptr,
    vs_ptr,
    pages_ptr,
    seq_len_ptr,
    ko_ptr,
    vo_ptr,
    stride_kc_blk: tl.int64,
    stride_kc_slot: tl.int64,
    stride_kc_head: tl.int64,
    stride_vc_blk: tl.int64,
    stride_vc_slot: tl.int64,
    stride_vc_head: tl.int64,
    stride_ks_blk: tl.int64,
    stride_ks_slot: tl.int64,
    stride_ks_head: tl.int64,
    stride_vs_blk: tl.int64,
    stride_vs_slot: tl.int64,
    stride_vs_head: tl.int64,
    stride_o_tok: tl.int64,
    stride_o_head: tl.int64,
    block_size: tl.constexpr,
    D: tl.constexpr,
):
    tok = tl.program_id(0)
    head = tl.program_id(1)
    if tok >= tl.load(seq_len_ptr):
        return
    page = tl.load(pages_ptr + tok // block_size).to(tl.int64)
    slot = tok % block_size
    offs = tl.arange(0, D)
    k_s = tl.load(
        ks_ptr + page * stride_ks_blk + slot * stride_ks_slot + head * stride_ks_head
    )
    k = tl.load(
        kc_ptr + page * stride_kc_blk + slot * stride_kc_slot
        + head * stride_kc_head + offs
    ).to(tl.float32) * k_s
    v_s = tl.load(
        vs_ptr + page * stride_vs_blk + slot * stride_vs_slot + head * stride_vs_head
    )
    v = tl.load(
        vc_ptr + page * stride_vc_blk + slot * stride_vc_slot
        + head * stride_vc_head + offs
    ).to(tl.float32) * v_s
    o_off = tok * stride_o_tok + head * stride_o_head + offs
    tl.store(ko_ptr + o_off, k.to(tl.float16))
    tl.store(vo_ptr + o_off, v.to(tl.float16))


def make_int8_bridge_convert(
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
):
    """INT8 counterpart of :func:`make_int4_bridge_convert` (plain FP16 out)."""

    def convert(key_cache, value_cache, block_table, seq_lens, key_out, value_out,
                k_scale=None, v_scale=None):
        del k_scale, v_scale
        block_size = int(key_cache.shape[1])
        num_kv_heads = int(key_cache.shape[2])
        ko = key_out.flatten(0, 1)
        vo = value_out.flatten(0, 1)
        num_tokens = min(int(block_table.shape[1]) * block_size, int(ko.shape[0]))
        _int8_pages_to_fp16_kernel[(num_tokens, num_kv_heads)](
            key_cache, value_cache, k_scale_cache, v_scale_cache,
            block_table, seq_lens, ko, vo,
            key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
            value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
            k_scale_cache.stride(0), k_scale_cache.stride(1), k_scale_cache.stride(2),
            v_scale_cache.stride(0), v_scale_cache.stride(1), v_scale_cache.stride(2),
            ko.stride(0), ko.stride(1),
            block_size=block_size,
            D=int(key_out.shape[-1]),
            num_warps=2,
        )

    return convert

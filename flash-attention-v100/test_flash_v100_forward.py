#!/usr/bin/env python3
"""Numeric check: C++ clipboard vs the original Python plan+kernel path.

Why: prove flash_v100_forward is the same math as the Python clipboard
(not a new kernel, not a layout bug) before AttentionImpl relies on it.

Oracle is `_flash_attn_*_paged_python` (the old host clipboard). The
public `flash_attn_*_paged` wrappers may already route to C++, so
comparing against those would be C++ vs C++.

Lab venv only. Do not install into ~/1cat-1.5.0/venv. Tiny tensors on
the leftover VRAM of GPU 0 while production :8000 stays up.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# This file lives next to the source package, which has no CUDA .so.
# Leave that dir on sys.path and `import flash_attn_v100` binds the source
# tree, then `import flash_attn_v100_cuda` can load a leftover *top-level*
# lab .so (old 12-arg forward, no decode hints). Use the installed lab
# venv package instead.
_src_root = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p).resolve() != _src_root]

import torch

from flash_attn_v100 import (
    cpp_clipboard_hits,
    flash_attn_decode_paged,
    flash_attn_prefill_paged,
    flash_v100_forward,
    fp8_e5m2_paged_kv_to_fp16,
)
from flash_attn_v100.flash_attn_interface import (
    _flash_attn_decode_paged_python,
    _flash_attn_prefill_paged_python,
)


def _stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.detach().float()
    bf = b.detach().float()
    d = (af - bf).abs()
    denom = torch.maximum(af.abs(), bf.abs()).clamp_min(1e-6)
    return {
        "max_abs": float(d.max().item()),
        "mean_abs": float(d.mean().item()),
        "max_rel": float((d / denom).max().item()),
        "n": int(d.numel()),
    }


def _pass(stats: dict[str, float], atol: float) -> bool:
    return stats["max_abs"] <= atol


def _report(name: str, stats: dict[str, float], atol: float) -> bool:
    ok = _pass(stats, atol)
    tag = "PASS" if ok else "FAIL"
    print(
        f"  {tag} {name}: max_abs={stats['max_abs']:.6g} "
        f"mean_abs={stats['mean_abs']:.6g} max_rel={stats['max_rel']:.6g} "
        f"atol={atol} n={stats['n']}"
    )
    return ok


def _as_packed_3d(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Hybrid TP packs H_kv*D: (N, page, H_kv, D) → (N, page, H_kv*D)."""
    n, page, h_kv, dim = k.shape
    return k.reshape(n, page, h_kv * dim), v.reshape(n, page, h_kv * dim)


def _pack_pages(
    *,
    batch: int,
    seq_lens: list[int],
    block_size: int,
    h_kv: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_blocks = max((s + block_size - 1) // block_size for s in seq_lens)
    num_blocks = batch * max_blocks
    k = torch.zeros(num_blocks, block_size, h_kv, dim, device=device, dtype=dtype)
    v = torch.zeros_like(k)
    table = torch.zeros(batch, max_blocks, device=device, dtype=torch.int32)
    lens = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    phys = 0
    for b, slen in enumerate(seq_lens):
        nblk = (slen + block_size - 1) // block_size
        for i in range(nblk):
            table[b, i] = phys
            start = i * block_size
            take = min(block_size, slen - start)
            k[phys, :take].normal_(generator=gen)
            v[phys, :take].normal_(generator=gen)
            phys += 1
    return k, v, table, lens


def _to_e5m2_u8(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e5m2).view(torch.uint8)


def run_decode_fp16(
    *,
    device: torch.device,
    gen: torch.Generator,
    batch: int,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    seq_lens: list[int],
    atol: float,
) -> bool:
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=batch,
        seq_lens=seq_lens,
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q = torch.empty(batch, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_decode_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=None,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k,
        v,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="auto",
    )
    return _report("decode fp16 vs Python decode_paged", _stats(cpp, py), atol)


def run_prefill_fp16(
    *,
    device: torch.device,
    gen: torch.Generator,
    batch: int,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    q_len: int,
    seq_lens: list[int],
    atol: float,
) -> bool:
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=batch,
        seq_lens=seq_lens,
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q = torch.empty(batch, q_len, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_prefill_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        out_original=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k,
        v,
        table,
        lens,
        max_query_len=q_len,
        softmax_scale=scale,
        kv_cache_dtype="auto",
    )
    return _report("prefill fp16 vs Python prefill_paged", _stats(cpp, py), atol)


def run_decode_fp8(
    *,
    device: torch.device,
    gen: torch.Generator,
    batch: int,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    seq_lens: list[int],
    atol_expand: float,
    atol_native: float,
) -> bool:
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=batch,
        seq_lens=seq_lens,
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    k_u8 = _to_e5m2_u8(k)
    v_u8 = _to_e5m2_u8(v)
    q = torch.empty(batch, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)

    k_ws = torch.empty_like(k)
    v_ws = torch.empty_like(v)
    fp8_e5m2_paged_kv_to_fp16(k_u8, v_u8, table, lens, k_ws, v_ws, 1.0, 1.0)
    py_expand = _flash_attn_decode_paged_python(
        q,
        k_ws,
        v_ws,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=None,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k_u8,
        v_u8,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="fp8_e5m2",
        k_scale=1.0,
        v_scale=1.0,
    )
    ok_expand = _report(
        "decode fp8 C++ vs Python expand-then-fp16",
        _stats(cpp, py_expand),
        atol_expand,
    )
    py_native = _flash_attn_decode_paged_python(
        q,
        k_u8,
        v_u8,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="fp8_e5m2",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=None,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    ok_native = _report(
        "decode fp8 C++ vs Python native fp8 decode",
        _stats(cpp, py_native),
        atol_native,
    )
    return ok_expand and ok_native


def run_prefill_fp8(
    *,
    device: torch.device,
    gen: torch.Generator,
    batch: int,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    q_len: int,
    seq_lens: list[int],
    atol_expand: float,
    atol_native: float,
) -> bool:
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=batch,
        seq_lens=seq_lens,
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    k_u8 = _to_e5m2_u8(k)
    v_u8 = _to_e5m2_u8(v)
    q = torch.empty(batch, q_len, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)

    k_ws = torch.empty_like(k)
    v_ws = torch.empty_like(v)
    fp8_e5m2_paged_kv_to_fp16(k_u8, v_u8, table, lens, k_ws, v_ws, 1.0, 1.0)
    py_expand = _flash_attn_prefill_paged_python(
        q,
        k_ws,
        v_ws,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        out_original=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k_u8,
        v_u8,
        table,
        lens,
        max_query_len=q_len,
        softmax_scale=scale,
        kv_cache_dtype="fp8_e5m2",
        k_scale=1.0,
        v_scale=1.0,
    )
    ok_expand = _report(
        "prefill fp8 C++ vs Python expand-then-fp16",
        _stats(cpp, py_expand),
        atol_expand,
    )
    py_native = _flash_attn_prefill_paged_python(
        q,
        k_u8,
        v_u8,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        out_original=None,
        kv_cache_dtype="fp8_e5m2",
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        anchor_lens=None,
        anchored_window=0,
    )
    ok_native = _report(
        "prefill fp8 C++ vs Python native fp8 prefill",
        _stats(cpp, py_native),
        atol_native,
    )
    return ok_expand and ok_native


def run_decode_fp8_scrambled(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """Physical pages 7,2,5 — identity tables hid the expand packing bug."""
    scale = dim**-0.5
    slen = 48
    phys = [7, 2, 5]
    nblk = (slen + block_size - 1) // block_size
    assert nblk == len(phys)
    num_blocks = 8
    k = torch.zeros(num_blocks, block_size, h_kv, dim, device=device, dtype=torch.float16)
    v = torch.zeros_like(k)
    for i, p in enumerate(phys):
        take = min(block_size, slen - i * block_size)
        k[p, :take].normal_(generator=gen)
        v[p, :take].normal_(generator=gen)
    table = torch.tensor([phys], device=device, dtype=torch.int32)
    lens = torch.tensor([slen], device=device, dtype=torch.int32)
    k_u8 = _to_e5m2_u8(k)
    v_u8 = _to_e5m2_u8(v)
    q = torch.empty(1, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_decode_paged_python(
        q,
        k_u8,
        v_u8,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="fp8_e5m2",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=slen,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k_u8,
        v_u8,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="fp8_e5m2",
        k_scale=1.0,
        v_scale=1.0,
        max_seq_len_hint=slen,
    )
    return _report("decode fp8 scrambled pages vs Python native", _stats(cpp, py), atol)


def run_decode_fp8_seq_past_table(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """FP8 expand: seq=48 on a 2-page table must not walk block_table."""
    scale = dim**-0.5
    k, v, table, _ = _pack_pages(
        batch=1,
        seq_lens=[32],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    k_u8 = _to_e5m2_u8(k)
    v_u8 = _to_e5m2_u8(v)
    q = torch.empty(1, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    lens32 = torch.tensor([32], device=device, dtype=torch.int32)
    lens48 = torch.tensor([48], device=device, dtype=torch.int32)
    short = flash_v100_forward(
        q,
        k_u8,
        v_u8,
        table,
        lens32,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="fp8_e5m2",
    )
    long = flash_v100_forward(
        q,
        k_u8,
        v_u8,
        table,
        lens48,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="fp8_e5m2",
    )
    return _report(
        "decode fp8 seq=48 on 2-page table vs seq=32",
        _stats(long, short),
        atol,
    )


def run_decode_seq_past_table(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """seq_len 48 on a 2-page table (32 tokens). Kernel must not OOB.

    Masked tail should softmax like a 32-token decode on the same pages.
    """
    scale = dim**-0.5
    k, v, table, _ = _pack_pages(
        batch=1,
        seq_lens=[32],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q = torch.empty(1, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    lens32 = torch.tensor([32], device=device, dtype=torch.int32)
    lens48 = torch.tensor([48], device=device, dtype=torch.int32)
    short = flash_v100_forward(
        q, k, v, table, lens32, max_query_len=1, softmax_scale=scale
    )
    long = flash_v100_forward(
        q, k, v, table, lens48, max_query_len=1, softmax_scale=scale
    )
    return _report(
        "decode seq=48 on 2-page table vs seq=32 (tail masked)",
        _stats(long, short),
        atol,
    )


def run_prefill_seq_past_table(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """M=32, seq_lens=48, 2-page table. Kernel must cap KV at table capacity."""
    scale = dim**-0.5
    k, v, table, _ = _pack_pages(
        batch=1,
        seq_lens=[32],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q = torch.empty(1, 32, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    lens32 = torch.tensor([32], device=device, dtype=torch.int32)
    lens48 = torch.tensor([48], device=device, dtype=torch.int32)
    short = flash_v100_forward(
        q, k, v, table, lens32, max_query_len=32, softmax_scale=scale
    )
    long = flash_v100_forward(
        q, k, v, table, lens48, max_query_len=32, softmax_scale=scale
    )
    return _report(
        "prefill seq=48 on 2-page table vs seq=32",
        _stats(long, short),
        atol,
    )


def run_prefill_partial_tile(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """seq=40: last KV tile is a partial WMMA_N (16) and partial BLOCK_N."""
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=1,
        seq_lens=[40],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q = torch.empty(1, 32, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_prefill_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        out_original=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q, k, v, table, lens, max_query_len=32, softmax_scale=scale
    )
    return _report("prefill seq=40 partial last tile vs Python", _stats(cpp, py), atol)


def run_decode_two_partitions(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """seq=300 with default ps=256 exercises the split-KV reduce kernel."""
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=1,
        seq_lens=[300],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q = torch.empty(1, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_decode_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=300,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k,
        v,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        max_seq_len_hint=300,
    )
    return _report("decode seq=300 two partitions vs Python", _stats(cpp, py), atol)


def run_decode_hinted(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    """Production-like: short seq on a padded block_table.

    Without max_seq_len_hint, C++ would plan from table capacity (512)
    instead of seq=128. That still attends correctly but is not the
    Python clipboard. This test requires the hinted .so.
    """
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=1,
        seq_lens=[128],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    pad = 32 - table.shape[1]
    if pad > 0:
        table = torch.cat(
            [
                table,
                torch.zeros(1, pad, device=device, dtype=torch.int32),
            ],
            dim=1,
        )
    q = torch.empty(1, heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_decode_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=128,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k,
        v,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="auto",
        max_seq_len_hint=128,
    )
    return _report("decode hinted seq=128 / table=512 vs Python", _stats(cpp, py), atol)


def run_wrapper_route(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    atol: float,
) -> bool:
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=1,
        seq_lens=[64],
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    q_dec = torch.empty(1, heads, dim, device=device, dtype=torch.float16)
    q_dec.normal_(generator=gen)
    before = cpp_clipboard_hits()
    via_wrap = flash_attn_decode_paged(
        q_dec, k, v, table, lens, softmax_scale=scale, max_seq_len_hint=64
    )
    via_cpp = flash_v100_forward(
        q_dec,
        k,
        v,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        max_seq_len_hint=64,
    )
    hits_ok = cpp_clipboard_hits() > before
    print(
        f"  {'PASS' if hits_ok else 'FAIL'} decode wrapper hit C++ "
        f"(hits {before}->{cpp_clipboard_hits()})"
    )
    ok = hits_ok and _report(
        "decode wrapper vs flash_v100_forward", _stats(via_wrap, via_cpp), atol
    )
    q_pre = torch.empty(1, 16, heads, dim, device=device, dtype=torch.float16)
    q_pre.normal_(generator=gen)
    before = cpp_clipboard_hits()
    pre_wrap = flash_attn_prefill_paged(q_pre, k, v, table, lens, softmax_scale=scale)
    pre_cpp = flash_v100_forward(
        q_pre, k, v, table, lens, max_query_len=16, softmax_scale=scale
    )
    hits_ok = cpp_clipboard_hits() > before
    print(
        f"  {'PASS' if hits_ok else 'FAIL'} prefill wrapper hit C++ "
        f"(hits {before}->{cpp_clipboard_hits()})"
    )
    ok = (
        ok
        and hits_ok
        and _report(
            "prefill wrapper vs flash_v100_forward", _stats(pre_wrap, pre_cpp), atol
        )
    )
    return ok


def run_decode_packed_3d(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    seq_lens: list[int],
    atol: float,
) -> bool:
    """C++ must view packed 3D (N, page, H_kv*D) as NHD. Oracle stays 4D."""
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=len(seq_lens),
        seq_lens=seq_lens,
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    k3, v3 = _as_packed_3d(k, v)
    q = torch.empty(len(seq_lens), heads, dim, device=device, dtype=torch.float16)
    q.normal_(generator=gen)
    py = _flash_attn_decode_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        window_size=(-1, -1),
        max_seq_len_hint=None,
        workspace_seq_capacity_hint=None,
        active_num_partitions=None,
        partition_size_hint=None,
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k3,
        v3,
        table,
        lens,
        max_query_len=1,
        softmax_scale=scale,
        kv_cache_dtype="auto",
    )
    return _report("decode packed 3D vs Python 4D NHD", _stats(cpp, py), atol)


def run_prefill_packed_3d(
    *,
    device: torch.device,
    gen: torch.Generator,
    heads: int,
    h_kv: int,
    dim: int,
    block_size: int,
    q_len: int,
    seq_lens: list[int],
    atol: float,
) -> bool:
    scale = dim**-0.5
    k, v, table, lens = _pack_pages(
        batch=len(seq_lens),
        seq_lens=seq_lens,
        block_size=block_size,
        h_kv=h_kv,
        dim=dim,
        device=device,
        dtype=torch.float16,
        gen=gen,
    )
    k3, v3 = _as_packed_3d(k, v)
    q = torch.empty(
        len(seq_lens), q_len, heads, dim, device=device, dtype=torch.float16
    )
    q.normal_(generator=gen)
    py = _flash_attn_prefill_paged_python(
        q,
        k,
        v,
        table,
        lens,
        softmax_scale=scale,
        out=None,
        out_original=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        anchor_lens=None,
        anchored_window=0,
    )
    cpp = flash_v100_forward(
        q,
        k3,
        v3,
        table,
        lens,
        max_query_len=q_len,
        softmax_scale=scale,
        kv_cache_dtype="auto",
    )
    return _report("prefill packed 3D vs Python 4D NHD", _stats(cpp, py), atol)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("FAIL no CUDA")
        return 2
    free, total = torch.cuda.mem_get_info(args.device)
    print(
        f"device={args.device} free={free/1024/1024:.0f} MiB "
        f"total={total/1024/1024:.0f} MiB"
    )
    if free < 64 * 1024 * 1024:
        print("FAIL leftover VRAM < 64 MiB; not touching production")
        return 2

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(20260917)

    # Production-like: Qwen3.8-27B GQA 24/4 D=256, block 16.
    heads, h_kv, dim, block = 24, 4, 256, 16
    print(f"shape H={heads} H_kv={h_kv} D={dim} block={block}")
    print(f"forward={flash_v100_forward}")

    results: list[bool] = []
    print("\n[1] decode fp16 B=1 seq=128")
    results.append(
        run_decode_fp16(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            seq_lens=[128],
            atol=1e-3,
        )
    )
    print("[2] decode fp16 B=2 seq=80/200")
    results.append(
        run_decode_fp16(
            device=device,
            gen=gen,
            batch=2,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            seq_lens=[80, 200],
            atol=1e-3,
        )
    )
    print("[3] prefill fp16 B=1 M=32 seq=32")
    results.append(
        run_prefill_fp16(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            q_len=32,
            seq_lens=[32],
            atol=1e-3,
        )
    )
    print("[4] prefill fp16 B=2 M=16 seq=48/64")
    results.append(
        run_prefill_fp16(
            device=device,
            gen=gen,
            batch=2,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            q_len=16,
            seq_lens=[48, 64],
            atol=1e-3,
        )
    )
    print("[5] decode fp8 e5m2 B=1 seq=128")
    results.append(
        run_decode_fp8(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            seq_lens=[128],
            atol_expand=1e-3,
            atol_native=5e-2,
        )
    )
    print("[6b] decode fp8 scrambled physical pages (not identity table)")
    results.append(
        run_decode_fp8_scrambled(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=5e-2,
        )
    )
    print("[6] prefill fp8 e5m2 B=1 M=32 seq=32")
    results.append(
        run_prefill_fp8(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            q_len=32,
            seq_lens=[32],
            atol_expand=1e-3,
            atol_native=5e-2,
        )
    )
    print("[6e] decode fp8 seq past table (expand must not OOB)")
    results.append(
        run_decode_fp8_seq_past_table(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=5e-2,
        )
    )
    print("[6c] decode seq past table (device must not OOB)")
    results.append(
        run_decode_seq_past_table(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=1e-2,
        )
    )
    print("[6d] prefill seq past table (device must not OOB)")
    results.append(
        run_prefill_seq_past_table(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=1e-2,
        )
    )
    print("[6f] prefill partial last WMMA tile (seq=40, not a tile multiple)")
    results.append(
        run_prefill_partial_tile(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=1e-3,
        )
    )
    print("[6g] decode two partitions (seq=300, ps=256)")
    results.append(
        run_decode_two_partitions(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=1e-3,
        )
    )
    print("[7] decode hint: seq=128 on table padded to 512 tokens")
    results.append(
        run_decode_hinted(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=1e-3,
        )
    )
    print("[8] wrappers flash_attn_*_paged route to C++")
    results.append(
        run_wrapper_route(
            device=device,
            gen=gen,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=block,
            atol=1e-3,
        )
    )

    # Hybrid Qwen3.5: attention page == mamba page (1568). Decode already
    # passed leftover-VRAM as a one-off; keep it in the suite. Prefill at
    # 1568 was untested (WMMA groups 16 tokens, not KV page size).
    hybrid = 1568
    print("\n[9] decode fp16 hybrid page=1568 seq=200 (partial last page)")
    results.append(
        run_decode_fp16(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=hybrid,
            seq_lens=[200],
            atol=1e-3,
        )
    )
    print("[10] decode fp16 hybrid page=1568 seq=1600 (two pages)")
    results.append(
        run_decode_fp16(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=hybrid,
            seq_lens=[1600],
            atol=1e-3,
        )
    )
    print("[11] prefill fp16 hybrid page=1568 M=32 seq=40 (partial WMMA tile)")
    results.append(
        run_prefill_fp16(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=hybrid,
            q_len=32,
            seq_lens=[40],
            atol=1e-3,
        )
    )
    print("[12] prefill fp16 hybrid page=1568 M=32 seq=1600 (spans two pages)")
    results.append(
        run_prefill_fp16(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=hybrid,
            q_len=32,
            seq_lens=[1600],
            atol=1e-3,
        )
    )
    print("[13] decode packed 3D H_kv*D page=1568 (TP shard H=12 H_kv=2)")
    results.append(
        run_decode_packed_3d(
            device=device,
            gen=gen,
            heads=12,
            h_kv=2,
            dim=dim,
            block_size=hybrid,
            seq_lens=[200],
            atol=1e-3,
        )
    )
    print("[14] prefill packed 3D H_kv*D page=1568 M=32 seq=40")
    results.append(
        run_prefill_packed_3d(
            device=device,
            gen=gen,
            heads=12,
            h_kv=2,
            dim=dim,
            block_size=hybrid,
            q_len=32,
            seq_lens=[40],
            atol=1e-3,
        )
    )
    print("[15] decode fp8 e5m2 hybrid page=1568 seq=200")
    results.append(
        run_decode_fp8(
            device=device,
            gen=gen,
            batch=1,
            heads=heads,
            h_kv=h_kv,
            dim=dim,
            block_size=hybrid,
            seq_lens=[200],
            atol_expand=1e-3,
            atol_native=5e-2,
        )
    )

    ok = all(results)
    print("\n" + ("ALL PASS" if ok else "SOME FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    # Do not inherit a production CUDA graph / device mask.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    sys.exit(main())

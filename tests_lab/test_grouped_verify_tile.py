#!/usr/bin/env python3
"""GQA 6:1 grouped-verify tile launcher. Leftover GPU0 if free enough.

Does not bounce production. Skips if no CUDA or the tiled op is missing.
"""
from __future__ import annotations

import os

import torch


def main() -> int:
    os.environ.setdefault("VLLM_KV_CACHE_PAGES_CHECK", "1")
    from vllm.v1.core.kv_cache_pages import grouped_verify_tile_plan

    if grouped_verify_tile_plan([8], 12, 2) != 2:
        print("FAIL cpu tile plan")
        return 1
    print("PASS cpu grouped_verify_tile_plan 12/2 T=8 → 2")

    if not torch.cuda.is_available():
        print("SKIP no CUDA")
        return 0
    free = torch.cuda.mem_get_info(0)[0]
    if free < 256 * 1024 * 1024:
        print("SKIP leftover VRAM", free)
        return 0
    try:
        from flash_attn_v100 import flash_attn_grouped_verify_tiled
    except ImportError:
        print("SKIP flash_attn_grouped_verify_tiled not exported")
        return 0
    t, h, d = 8, 12, 256
    kv_heads = 2
    page, n_blocks = 64, 4
    q = torch.randn(t, h, d, device="cuda", dtype=torch.float16)
    k = torch.randint(0, 256, (n_blocks, page, kv_heads, d), device="cuda", dtype=torch.uint8)
    v = torch.randint(0, 256, (n_blocks, page, kv_heads, d), device="cuda", dtype=torch.uint8)
    bt = torch.arange(n_blocks, device="cuda", dtype=torch.int32).view(1, n_blocks)
    sl = torch.tensor([page], device="cuda", dtype=torch.int32)
    out = torch.zeros_like(q)
    flash_attn_grouped_verify_tiled(
        q, k, v, bt, sl, softmax_scale=d**-0.5, out=out, kv_cache_dtype="fp8_e5m2"
    )
    print("PASS leftover GPU grouped_verify_tiled 12/2")

    # Packed seqs=2, per-request Q=8: workspace must follow query_start_loc, not q rows.
    q2 = torch.randn(16, h, d, device="cuda", dtype=torch.float16)
    bt2 = torch.arange(n_blocks, device="cuda", dtype=torch.int32).view(1, n_blocks).repeat(2, 1)
    sl2 = torch.tensor([page, page], device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, 8, 16], device="cpu", dtype=torch.int32)
    out2 = torch.zeros_like(q2)
    flash_attn_grouped_verify_tiled(
        q2,
        k,
        v,
        bt2,
        sl2,
        query_start_loc=qsl,
        softmax_scale=d**-0.5,
        out=out2,
        kv_cache_dtype="fp8_e5m2",
    )
    print("PASS leftover GPU grouped_verify_tiled packed seqs2 Q=8")

    # Mixed Q=8 and Q=16 in one tiled call: C++ must re-view workspace per lens.
    q3 = torch.randn(24, h, d, device="cuda", dtype=torch.float16)
    bt3 = torch.arange(n_blocks, device="cuda", dtype=torch.int32).view(1, n_blocks).repeat(2, 1)
    sl3 = torch.tensor([page, page], device="cuda", dtype=torch.int32)
    qsl3 = torch.tensor([0, 8, 24], device="cpu", dtype=torch.int32)
    out3 = torch.zeros_like(q3)
    flash_attn_grouped_verify_tiled(
        q3,
        k,
        v,
        bt3,
        sl3,
        query_start_loc=qsl3,
        softmax_scale=d**-0.5,
        out=out3,
        kv_cache_dtype="fp8_e5m2",
    )
    print("PASS leftover GPU grouped_verify_tiled mixed Q=8+16")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

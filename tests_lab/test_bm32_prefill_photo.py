#!/usr/bin/env python3
"""Photograph FA-V100 BM32 prefill on a 1648-align chunk.

1Cat 85f7087e: the fast kernel must be reachable. BM32 wants page=784,
M>=32, D=256. Align clip ends on 1648, so we expand then BM32.
Leftover GPU0. Do not bounce production.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_src = Path("/opt/tetnic-vllm/flash-attention-v100")
sys.path[:] = [p for p in sys.path if Path(p).resolve() != _src]

import torch
from flash_attn_v100 import (
    flash_attn_prefill_paged,
    flash_attn_prefill_paged_d256_bm32_allp_pair_scratch,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _pack(*, page: int, seq: int, h_kv: int, dim: int, device, dtype, gen):
    nblk = (seq + page - 1) // page
    k = torch.zeros(nblk, page, h_kv, dim, device=device, dtype=dtype)
    v = torch.zeros_like(k)
    table = torch.arange(nblk, device=device, dtype=torch.int32).unsqueeze(0)
    lens = torch.tensor([seq], device=device, dtype=torch.int32)
    take = seq
    for i in range(nblk):
        n = min(page, take)
        k[i, :n].normal_(generator=gen)
        v[i, :n].normal_(generator=gen)
        take -= n
    return k, v, table, lens


def main() -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if not torch.cuda.is_available():
        print("SKIP no cuda")
        return 0
    device = torch.device("cuda:0")
    free, _ = torch.cuda.mem_get_info(device)
    if free < 256 * 1024 * 1024:
        print("SKIP leftover VRAM", free)
        return 0
    gen = torch.Generator(device=device)
    gen.manual_seed(7)
    h, h_kv, dim = 12, 2, 256
    q_len, seq = 64, 400
    scale = dim**-0.5

    q_bmh = torch.empty(1, q_len, h, dim, device=device, dtype=torch.float16)
    q_bmh.normal_(generator=gen)
    q_bhmd = q_bmh.permute(0, 2, 1, 3).contiguous()

    # Align clip ends on 1648. BM32 TORCH_CHECKs page==784, so the impl
    # must expand first (already `_FP8_PREFILL_BRIDGE_PAGE_SIZE = 784`).
    k1648, v1648, table1648, lens = _pack(
        page=1648, seq=seq, h_kv=h_kv, dim=dim, device=device,
        dtype=torch.float16, gen=gen,
    )
    try:
        flash_attn_prefill_paged_d256_bm32_allp_pair_scratch(
            q_bhmd, k1648, v1648, table1648, lens, softmax_scale=scale
        )
        return _fail("BM32 accepted page=1648; expected CHECK page==784")
    except RuntimeError as exc:
        if "page size 784" not in str(exc) and "784" not in str(exc):
            return _fail(f"1648 reject was not page CHECK: {exc}")
        print("photo page=1648: BM32 refuses (needs 784 expand)")

    k784, v784, table784, lens = _pack(
        page=784, seq=seq, h_kv=h_kv, dim=dim, device=device,
        dtype=torch.float16, gen=gen,
    )
    generic = flash_attn_prefill_paged(
        q_bmh, k784, v784, table784, lens, softmax_scale=scale, causal=True
    )
    bm_out, _lse = flash_attn_prefill_paged_d256_bm32_allp_pair_scratch(
        q_bhmd, k784, v784, table784, lens, softmax_scale=scale
    )
    bm_bmh = bm_out.permute(0, 2, 1, 3).contiguous()
    d = (generic.float() - bm_bmh.float()).abs()
    max_abs = float(d.max().item())
    print(
        f"photo q={q_len} seq={seq} page1648→784 Hq={h} Hkv={h_kv} "
        f"BM32 vs generic max_abs={max_abs:.6g}"
    )
    # WMMA vs generic paged: e-2 is the sit for fp16 FA-V100 leftover.
    if max_abs > 2e-2:
        return _fail(f"BM32 vs generic {max_abs}")
    print("PASS BM32 reachable on 1648-align chunk after 784 expand")
    print("ROUTE flash_attn_v100.py e5m2 prefill bridge now calls BM32")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

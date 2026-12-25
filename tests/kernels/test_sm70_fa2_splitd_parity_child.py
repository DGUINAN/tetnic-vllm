# SPDX-License-Identifier: BSD-3-Clause
"""Child harness for test_sm70_fa2_splitd_parity.py: loads ONE library and
runs the deterministic Split-D cases, dumping tensors as JSON lists.

Case shapes (mirror tests_lab/bench_sm70_prefill_attn.py usage):
  D=256, Hq=6, Hkv=1 (Qwen3.8 GQA at TP=2), FP16, causal, scale=1/16.
  dense:  B=1, q_len=128, kv_len=128  (kernel needs q%64==0, kv%32==0)
  paged:  B=1, q_len=128, page_size=32, kv_len=512
"""

import torch

B, HQ, HKV, D = 1, 6, 1, 256
SCALE = 0.25 ** 0.5  # 1/sqrt(64)... no: causal scale 1/16 -> 0.0625
SCALE = 1.0 / 16.0


def _qkv(q_len, kv_len, seed):
    torch.manual_seed(seed)
    q = torch.randn(B, q_len, HQ, D, device="cuda", dtype=torch.float16) * 0.1
    k = torch.randn(B, kv_len, HKV, D, device="cuda", dtype=torch.float16) * 0.1
    v = torch.randn(B, kv_len, HKV, D, device="cuda", dtype=torch.float16) * 0.1
    return q, k, v


def run(which: str) -> dict:
    ops = torch.ops._vllm_fa2_C
    if which == "dense":
        q, k, v = _qkv(128, 128, seed=5)
        out = torch.empty_like(q)
        ops.sm70_d256_splitd_n32_dense_fwd(q, k, v, out, SCALE, True)
        return {"out": out.cpu()}
    if which == "paged":
        # Paged layout: k/v are [B, num_pages*page_size, Hkv, D] physical
        # slots; block_table [B, num_pages] gives physical page per logical
        # row. kernel needs kv_len % kBlockN(32) == 0, q % kBlockM(64) == 0.
        q, _, v = _qkv(128, 512, seed=9)
        page_size = 32
        num_pages = 512 // page_size  # 16
        block_table = torch.arange(
            num_pages, device="cuda", dtype=torch.int32
        ).reshape(1, num_pages)
        kv = torch.randn(
            B, num_pages * page_size, HKV, D, device="cuda", dtype=torch.float16
        ) * 0.1
        out = torch.empty_like(q)
        # paged_fwd(&q, &k, &v, &block_table, &out, kv_len, scale, causal)
        #   where k = the paged KV tensor (num_pages*page_size rows)
        ops.sm70_d256_splitd_n32_paged_fwd(
            q, kv, v, block_table, out, 512, SCALE, True
        )
        return {"out": out.cpu()}
    raise ValueError(which)
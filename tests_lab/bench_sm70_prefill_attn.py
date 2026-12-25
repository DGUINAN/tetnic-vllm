#!/usr/bin/env python3
"""Prefill attention on V100 at 2K vs 8K chunks (tetnic item 10, 2026-09-27).

Per-GPU shape of Qwen3.8-27B full attention: D=256, 6 query heads per KV
head; --tp picks the head counts (24 q / 4 kv heads in total). For each
(chunk Q, context KV) it times

  bm32     today's production path for a chunk with prefix: FP16 pages of
           784 (after the FP8 bridge) + flash_attn_v100 BM32 kernel
  splitd   1Cat's exact dense Split-D kernel (contiguous K/V)
  79t      1Cat's Q8000/Q8192 GQA6 kernel, run once per KV head
           (only for 8000 <= Q <= 8192)
  v37      1Cat's general GQA6 kernel (64 <= Q <= 8192, Q % 64 == 0,
           KV > Q), once per KV head; reports its raw scratch (not in torch)

With align-mode prefix caching (page 1648) a "8K" chunk is 6592 tokens
(4 pages), so the Q=6592 rows are the production shape.

and checks each against an FP32 reference on sampled query rows.
TFLOPS use the causal-with-prefix count 4*Hq*D*(Q*(KV-Q) + Q*(Q+1)/2).

usage: PYTHONPATH=<graft> python tests_lab/bench_sm70_prefill_attn.py [--tp 2]
"""

import argparse
import time

import torch

from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401  (loads ops)

D, SCALE, PAGE, GQA = 256, 0.0625, 784, 6
FA2 = torch.ops._vllm_fa2_C


def timeit(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def reference_rows(q, k, v, rows):
    """FP32 causal attention (query row i sees keys < KV-Q+i+1) on rows."""
    Q, KV, hkv = q.shape[1], k.shape[1], k.shape[2]
    out = []
    for r in rows.tolist():
        lim = KV - Q + r + 1
        qs = q[0, r].float().view(hkv, GQA, D)
        ks, vs = k[0, :lim].float(), v[0, :lim].float()
        s = torch.einsum("hgd,khd->hgk", qs, ks) * SCALE
        out.append(torch.einsum("hgk,khd->hgd", s.softmax(-1), vs).reshape(-1, D))
    return torch.stack(out)


def run_79t(q, k, v, out):
    Q = q.shape[1]
    op = (FA2.sm70_d256_gqa_architecture_fwd if Q == 8000
          else FA2.sm70_d256_gqa_architecture_q8192_fwd)
    pad = 8192 - Q if Q > 8000 else 0
    for h in range(k.shape[2]):
        gq = q[:, :, h * GQA:(h + 1) * GQA]
        if pad:
            gq = torch.cat([gq.new_zeros(1, pad, GQA, D), gq], 1)
        go = torch.empty_like(gq, memory_format=torch.contiguous_format)
        op(gq.contiguous(), k[:, :, h:h + 1].contiguous(),
           v[:, :, h:h + 1].contiguous(), go, SCALE, True)
        out[:, :, h * GQA:(h + 1) * GQA] = go[:, pad:]
    return out


def run_v37(q, k, v, out):
    for h in range(k.shape[2]):
        heads = slice(h * GQA, (h + 1) * GQA)
        go = torch.empty_like(q[:, :, heads], memory_format=torch.contiguous_format)
        FA2.sm70_d256_gqa_v37_fwd(q[:, :, heads].contiguous(),
                                  k[:, :, h:h + 1].contiguous(),
                                  v[:, :, h:h + 1].contiguous(), go, SCALE, True)
        out[:, :, heads] = go
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    args = ap.parse_args()
    hkv = 4 // args.tp if args.tp <= 4 else 1
    hq = hkv * GQA
    from flash_attn_v100 import flash_attn_prefill_paged_d256_bm32_allp_pair_scratch
    print(f"prefill attention per GPU: TP={args.tp} Hq={hq} Hkv={hkv} D={D}")
    cases = [(2048, 2048), (2048, 16384), (2048, 32768), (8192, 8192),
             (8000, 16000), (8192, 16384), (8192, 32768), (8192, 65536),
             (6592, 13184), (6592, 32960), (6592, 65920), (6592, 131840)]
    for Q, KV in cases:
        torch.manual_seed(0)
        q = torch.randn(1, Q, hq, D, device="cuda", dtype=torch.float16)
        k = torch.randn(1, KV, hkv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(1, KV, hkv, D, device="cuda", dtype=torch.float16)
        rows = torch.tensor(sorted({0, 1, 63, Q // 2, Q - 2, Q - 1}), device="cuda")
        ref = reference_rows(q, k, v, rows)
        flops = 4 * hq * D * (Q * (KV - Q) + Q * (Q + 1) / 2)

        nblk = -(-KV // PAGE)
        kp = k.new_zeros(nblk * PAGE, hkv, D)
        vp = v.new_zeros(nblk * PAGE, hkv, D)
        kp[:KV], vp[:KV] = k[0], v[0]
        kp, vp = kp.view(nblk, PAGE, hkv, D), vp.view(nblk, PAGE, hkv, D)
        bt = torch.arange(nblk, device="cuda", dtype=torch.int32).unsqueeze(0)
        sl = torch.tensor([KV], device="cuda", dtype=torch.int32)

        def bm32():
            qb = q.permute(0, 2, 1, 3).contiguous()
            o, _ = flash_attn_prefill_paged_d256_bm32_allp_pair_scratch(
                qb, kp, vp, bt, sl, softmax_scale=SCALE)
            return o.permute(0, 2, 1, 3)

        def splitd():
            o = torch.empty_like(q)
            return FA2.sm70_d256_splitd_n32_dense_fwd(q, k, v, o, SCALE, True)

        runs = [("bm32", bm32), ("splitd", splitd)]
        if 8000 <= Q <= 8192:
            runs.append(("79t", lambda: run_79t(q, k, v, torch.empty_like(q))))
        if Q % 64 == 0 and KV > Q and hasattr(FA2, "sm70_d256_gqa_v37_fwd"):
            runs.append(("v37", lambda: run_v37(q, k, v, torch.empty_like(q))))
        for name, fn in runs:
            try:
                free0 = torch.cuda.mem_get_info()[0]
                o = fn()
                torch.cuda.synchronize()
                raw = (free0 - torch.cuda.mem_get_info()[0]) / 2**20
                got = o[0, rows].float()
                err = ((got - ref).norm() / ref.norm()).item()
                mx = (got - ref).abs().max().item()
                t = timeit(fn)
                print(f"Q={Q:5d} KV={KV:6d} {name:7s} {t * 1e3:8.2f} ms "
                      f"{flops / t / 1e12:5.1f} TF  relL2={err:.2e} max={mx:.2e} "
                      f"new_dev_mem={raw:.0f}MiB",
                      flush=True)
            except Exception as e:  # report and continue
                print(f"Q={Q:5d} KV={KV:6d} {name:7s} FAILED "
                      f"{type(e).__name__}: {e}"[:200], flush=True)
        del q, k, v, kp, vp
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

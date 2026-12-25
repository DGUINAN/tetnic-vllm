#!/usr/bin/env python3
"""1Cat's 79T Q4096 prefill attention vs tetnic's v2 kernel (2026-10-31).

Production chunk shape: Q = 4096 new tokens attending causally (end-aligned)
to KV = prefix + Q keys, D = 256, GQA 6. --tp picks the per-GPU head counts
(Qwen3.8-27B: 24 q / 4 kv heads in total; TP=2 -> 12 / 2).

  v2   tetnic `vllm._prefill_attn_sm70_C.prefill_attn_v2_fwd` (exact, prod)
  79t  1Cat Q4096 kernel from the standalone build `tetnic_sm70_79t.so`
       (op namespace `_tetnic_79t`), one call per KV head with its 6 q heads

Each is checked against an FP32 reference on sampled query rows. TFLOPS use
the causal-with-prefix count 4*Hq*D*(Q*(KV-Q) + Q*(Q+1)/2). Peak torch
memory per variant is reported (79T's score workspace comes from the torch
allocator).

usage: PYTHONPATH=<tree> python tests_lab/bench_sm70_79t_q4096.py \
           [--tp 2] [--kv 8192,32768,65536,131072,262144] [--so PATH]
"""

import argparse
import os
import time

import torch

D, SCALE, GQA, Q = 256, 0.0625, 6, 4096


def timeit(fn, iters):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def reference_rows(q, k, v, rows):
    """FP32 causal attention (end-aligned) for the given query rows."""
    q_len, kv_len, hq, hkv = q.shape[1], k.shape[1], q.shape[2], k.shape[2]
    out = torch.empty(len(rows), hq, D, dtype=torch.float32, device=q.device)
    kf, vf = k[0].float(), v[0].float()
    for i, r in enumerate(rows):
        limit = kv_len - q_len + r + 1
        for h in range(hq):
            kh = h // (hq // hkv)
            s = (q[0, r, h].float() @ kf[:limit, kh].T) * SCALE
            p = torch.softmax(s, dim=-1)
            out[i, h] = p @ vf[:limit, kh]
    return out


def run_79t(ops, q, k, v, out):
    hkv = k.shape[2]
    for h in range(hkv):
        heads = slice(h * GQA, (h + 1) * GQA)
        gq = q[:, :, heads].contiguous()
        go = torch.empty_like(gq)
        ops.sm70_d256_gqa_architecture_q4096_fwd(
            gq, k[:, :, h : h + 1].contiguous(), v[:, :, h : h + 1].contiguous(),
            go, SCALE, True)
        out[:, :, heads].copy_(go)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--kv", default="8192,32768,65536,131072,262144")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--so", default=os.path.expanduser(
        "~/src/wt-79t/build/sm70_79t/tetnic_sm70_79t.so"))
    args = ap.parse_args()
    torch.ops.load_library(args.so)
    ops79 = torch.ops._tetnic_79t
    assert ops79.sm70_d256_gqa_accumulation_bits() == 32
    import vllm._prefill_attn_sm70_C as v2

    hkv = 4 // args.tp
    hq = hkv * GQA
    dev = torch.device("cuda")
    torch.manual_seed(0)
    rows = [0, 1, 63, 64, 1000, 2047, 2048, 3000, 4000, 4095]
    print(f"TP={args.tp}: Hq={hq} Hkv={hkv} D={D} Q={Q}")
    print(f"{'KV':>7} {'kernel':>5} {'ms':>9} {'TFLOPS':>7} {'max err':>9} "
          f"{'mean err':>9} {'peak MiB':>9}")
    for kv in [int(x) for x in args.kv.split(",")]:
        q = torch.randn(1, Q, hq, D, dtype=torch.float16, device=dev)
        k = torch.randn(1, kv, hkv, D, dtype=torch.float16, device=dev)
        v = torch.randn(1, kv, hkv, D, dtype=torch.float16, device=dev)
        ref = reference_rows(q, k, v, rows)
        flops = 4 * hq * D * (Q * (kv - Q) + Q * (Q + 1) / 2)
        for name in ("v2", "79t"):
            out = torch.empty_like(q)
            if name == "v2":
                fn = lambda: v2.prefill_attn_v2_fwd(q, k, v, out, SCALE, True)  # noqa: E731
            else:
                fn = lambda: run_79t(ops79, q, k, v, out)  # noqa: E731
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t = timeit(fn, args.iters)
            peak = (torch.cuda.max_memory_allocated() - base) / 2**20
            err = (out[0, rows].float() - ref).abs()
            print(f"{kv:>7} {name:>5} {t * 1e3:9.2f} {flops / t / 1e12:7.1f} "
                  f"{err.max().item():9.2e} {err.mean().item():9.2e} {peak:9.0f}")
        del q, k, v, out, ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

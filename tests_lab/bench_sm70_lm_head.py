#!/usr/bin/env python3
"""LM head on V100: FP16 vs FP8, measured rather than assumed (2026-09-27).

Per-rank LM head at TP=2 (124,160 x 5,120). Variants:
  cublas_f16  F.linear on the FP16 weight (the target's verify path)
  tm_f16      1Cat TurboMind FP16 packed GEMM (today's draft candidates path)
  tm_fp8      TurboMind W8A16 on block-FP8 packed weight (tetnic L1)
Reports time per call at decode sizes, the VRAM each weight copy actually
takes (torch.cuda.memory_allocated delta), and error vs cublas_f16.
"""

import time

import torch

from vllm.model_executor.layers import sm70_dflash2_topk as m

N, K = 124160, 5120


def timeit(fn, iters=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    torch.manual_seed(0)
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
    ops = torch.ops._C
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    f16 = ops.sm70_f16_prepare(w)
    tm16_w, tm16_kld = f16[0], int(f16[1][0].item())
    torch.cuda.synchronize()
    mem_tm16 = torch.cuda.memory_allocated() - base
    base = torch.cuda.memory_allocated()

    class L:
        pass

    layer = L()
    m._prepare_fp8_lm_head(layer, w)
    torch.cuda.synchronize()
    mem_fp8 = torch.cuda.memory_allocated() - base
    print(f"weight VRAM: fp16 original {w.numel() * 2 / 2**20:.0f} MiB, "
          f"tm_f16 copy {mem_tm16 / 2**20:.0f} MiB, tm_fp8 copy {mem_fp8 / 2**20:.0f} MiB")
    print(f"{'M':>4s} {'cublas_f16':>11s} {'tm_f16':>8s} {'tm_fp8':>8s}  "
          f"{'GB/s f16/tm16/fp8':>22s}  err_tm16 err_fp8")
    for M in (8, 16, 32, 64):
        x = torch.randn(M, K, device="cuda", dtype=torch.float16)
        out16 = torch.empty(M, N, device="cuda", dtype=torch.float16)
        ref = torch.nn.functional.linear(x, w)

        def cb():
            torch.nn.functional.linear(x, w)

        def t16():
            ops.sm70_f16_gemm_out(out16, x, tm16_w, tm16_kld, False)

        def t8():
            return m._sm70_lm_head_logits(layer, x)

        a, b, c = timeit(cb), timeit(t16), timeit(t8)
        t16()
        e16 = ((out16.float() - ref.float()).norm() / ref.float().norm()).item()
        e8 = ((t8().float() - ref.float()).norm() / ref.float().norm()).item()
        gbs = [N * K * bpe / (t / 1e3) / 1e9 for bpe, t in ((2, a), (2, b), (1, c))]
        print(f"{M:4d} {a:11.3f} {b:8.3f} {c:8.3f}  {gbs[0]:6.0f}/{gbs[1]:4.0f}/{gbs[2]:4.0f}"
              f"            {e16:.1e}  {e8:.1e}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prefill GEMM efficiency on V100: 1Cat TurboMind FP8 W8A16 (prod path) vs
cuBLAS FP16 on the same shapes, and the cost of dequantizing FP8 -> FP16
(tetnic profile follow-up, 2026-09-27). GPU only.

Shapes are per TP=2 rank for Qwen3.8-27B (hidden 5120, intermediate 17408):
gate_up (merged), down, and square-ish projections, at prefill chunk
M = 2048 (long-prefill threshold) plus a few decode/verify sizes.

usage: python tests_lab/bench_sm70_fp8_gemm.py
"""

import time

import torch

from vllm.model_executor.layers.quantization.sm70_fp8_tm import prepare

SHAPES = {  # name: (N out, K in) per rank
    "gate_up": (2 * 8704, 5120),
    "down": (5120, 8704),
    "proj_5120x6144": (6144, 5120),
    "o_5120x3072": (5120, 3072),
}
MS = [8, 64, 512, 2048]
PEAK = 125e12  # V100 fp16 tensor peak (PCIe card, boost)


def timeit(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def block_fp8(w):
    n, k = w.shape
    wf = w.float().reshape(n // 128, 128, k // 128, 128)
    s = (wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0)
    q = (wf / s[:, None, :, None]).clamp(-448, 448).reshape(n, k)
    return q.to(torch.float8_e4m3fn), s.to(torch.bfloat16)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    print(f"{'shape':16s} {'M':>5s} {'tm_ms':>8s} {'tm_TF':>6s} {'cublas_ms':>9s} "
          f"{'cb_TF':>6s} {'dequant_ms':>10s} {'1cat_dense_ms':>13s} {'dn_TF':>6s} "
          f"{'auto_ms':>8s}")
    for name, (n, k) in SHAPES.items():
        w = torch.randn(n, k, device=dev, dtype=torch.float16) * 0.02
        q, s = block_fp8(w)
        tw, ts, meta = prepare(q, s.float(), 128, False)
        k_ld, q_ld = int(meta[0].item()), int(meta[1].item())
        w16 = w.contiguous()
        ws = torch.empty(n * k, device=dev, dtype=torch.float16)  # dequant workspace
        for m in MS:
            x = torch.randn(m, k, device=dev, dtype=torch.float16)
            out = torch.empty(m, n, device=dev, dtype=torch.float16)

            def tm():
                torch.ops._C.fp8_gemm_sm70_out(out, x, tw, ts, 128, k_ld, q_ld, False)

            def cb():
                torch.matmul(x, w16.t(), out=out)

            def deq():
                (q.to(torch.float16).reshape(n // 128, 128, k // 128, 128)
                 * s.to(torch.float16)[:, None, :, None]).reshape(n, k)

            def dense():  # 1Cat: dequant packed weight into ws, dense fp16 GEMM
                torch.ops._C.fp8_gemm_sm70_prefill_dispatch_out(
                    out, ws.data_ptr(), x, tw, ts, 128, k_ld, q_ld, False, 256)

            def auto():
                torch.ops._C.fp8_gemm_sm70_out_auto(out, x, tw, ts)

            t_tm, t_cb = timeit(tm), timeit(cb)
            t_dq = timeit(deq, 5) if m == MS[-1] else float("nan")
            try:
                t_dn = timeit(dense)
            except Exception as e:
                t_dn = float("nan"); print(f"  dense failed: {e}"[:160])
            try:
                t_au = timeit(auto)
            except Exception as e:
                t_au = float("nan"); print(f"  auto failed: {e}"[:160])
            fl = 2 * m * n * k
            print(f"{name:16s} {m:5d} {t_tm * 1e3:8.3f} {fl / t_tm / 1e12:6.1f} "
                  f"{t_cb * 1e3:9.3f} {fl / t_cb / 1e12:6.1f} {t_dq * 1e3:10.3f} "
                  f"{t_dn * 1e3:13.3f} {fl / t_dn / 1e12:6.1f} {t_au * 1e3:8.3f}")
    print(f"(tensor peak {PEAK / 1e12:.0f} TFLOPS; decode M <= 64 is bandwidth-bound: "
          f"compare ms, not TFLOPS)")


if __name__ == "__main__":
    main()

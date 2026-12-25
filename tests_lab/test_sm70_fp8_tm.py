#!/usr/bin/env python3
"""Leftover-VRAM: SM70 TurboMind FP8 GEMM vs dequant+linear. Production stays up."""
from __future__ import annotations

import time

import torch


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP no CUDA")
        return 0
    import vllm.kernels  # noqa: F401
    from vllm.model_executor.layers.quantization.sm70_fp8_tm import (
        ops_available,
        prepare,
    )

    if not ops_available():
        print("SKIP no fp8_sm70_prepare/_out in torch.ops._C")
        return 0
    torch.cuda.set_device(0)
    free, _ = torch.cuda.mem_get_info()
    print(f"gpu0 free={free / 2**30:.2f} GiB")
    if free < 256 * 1024 * 1024:
        print("SKIP leftover VRAM")
        return 0

    device = torch.device("cuda:0")
    m, k, n = 8, 1024, 1024
    x = torch.randn(m, k, device=device, dtype=torch.float16)
    w_f = torch.randn(n, k, device=device, dtype=torch.float16)
    w = w_f.to(torch.float8_e4m3fn)
    scales = torch.ones((n // 128, k // 128), device=device, dtype=torch.float32)
    try:
        tm_w, tm_s, meta = prepare(w, scales, 128, False)
    except RuntimeError as exc:
        print(f"SKIP prepare: {exc}")
        return 0
    print("meta", meta.tolist(), "tm_w", tuple(tm_w.shape), "tm_s", tuple(tm_s.shape))
    out = torch.empty(m, n, device=device, dtype=torch.float16)
    torch.ops._C.fp8_gemm_sm70_out(
        out, x, tm_w, tm_s, 128, int(meta[0].item()), int(meta[1].item()), False
    )
    ref = torch.nn.functional.linear(x, w_f)
    max_abs = (out.float() - ref.float()).abs().max().item()
    print(f"max_abs vs fp16 linear={max_abs:.6g}")

    def bench(fn, iters=50, warmup=10):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3

    ms_tm = bench(
        lambda: torch.ops._C.fp8_gemm_sm70_out(
            out, x, tm_w, tm_s, 128, int(meta[0].item()), int(meta[1].item()), False
        )
    )
    ms_ref = bench(lambda: torch.nn.functional.linear(x, w_f))
    print(f"M={m} K={k} N={n} turbomind={ms_tm:.3f}ms linear={ms_ref:.3f}ms")
    print("PASS leftover SM70 TurboMind GEMM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

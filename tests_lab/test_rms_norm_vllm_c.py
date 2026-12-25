#!/usr/bin/env python3
"""Leftover-VRAM: native ATen RMSNorm vs vllm_c at decode shapes.

T=8, H=5120, fp16 — one GDN/FA layer. 64 layers × this is the tax.
Does not bounce production.
"""
from __future__ import annotations

import time

import torch


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP no CUDA")
        return 0
    import vllm.kernels  # registers torch.ops._C.rms_norm
    torch.cuda.set_device(0)
    free, _ = torch.cuda.mem_get_info()
    print(f"gpu0 free={free / 2**30:.2f} GiB")
    if free < 64 * 1024 * 1024:
        print("SKIP leftover VRAM")
        return 0
    if not hasattr(torch.ops._C, "rms_norm"):
        print("FAIL torch.ops._C.rms_norm missing")
        return 1

    t, h = 8, 5120
    dtype = torch.float16
    device = torch.device("cuda:0")
    x = torch.randn(t, h, device=device, dtype=dtype)
    w = torch.ones(h, device=device, dtype=dtype)
    eps = 1e-6

    def native(x):
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
        return (y.to(dtype) * w).to(dtype)

    def vllm_c(x):
        out = torch.empty_like(x)
        torch.ops._C.rms_norm(out, x, w, eps)
        return out

    y_n = native(x)
    y_c = vllm_c(x)
    max_abs = (y_n.float() - y_c.float()).abs().max().item()
    print(f"max_abs native vs vllm_c={max_abs:.6g}")

    def bench(fn, n=200, warmup=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3

    ms_n = bench(lambda: native(x))
    ms_c = bench(lambda: vllm_c(x))
    print(
        f"T={t} H={h} native={ms_n:.3f}ms vllm_c={ms_c:.3f}ms "
        f"speedup={ms_n / ms_c:.2f}x  64-layers={ms_n * 64:.2f} vs {ms_c * 64:.2f} ms"
    )
    if max_abs > 0.05:
        print("FAIL numeric")
        return 1
    print("PASS leftover RMSNorm vllm_c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

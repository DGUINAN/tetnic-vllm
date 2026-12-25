#!/usr/bin/env python3
"""H2: 1Cat's CUTLASS 128x256 prefill GEMM gate widened to M >= 6500.

Runs the real ``_C`` dispatch (``fp8_gemm_sm70_prefill_dispatch_out``) on the
TP=2 per-rank shapes of Qwen3.8-27B for M across the gate, once with CUTLASS
allowed and once with ``VLLM_SM70_FP8_PREFILL_CUTLASS=0`` (cuBLAS). Checks:
which kernel ran (profiler), bitwise equality CUTLASS vs cuBLAS, error vs an
FP32 reference, and timing. GPU; needs the server down.

Usage: PYTHONPATH=<tree> python tests_lab/test_h2_cutlass_gate.py
Exit 0 = every M in [6500, 8192] took CUTLASS, M outside took cuBLAS, and
CUTLASS is as accurate as cuBLAS: error vs FP32 <= 1.05 x cuBLAS's (gate_up has
no FP32 reference, so it must be bitwise equal). Bitwise equality is printed
for every shape. It is not required for the others: at down M=7333 cuBLAS picks
another algorithm and is the less accurate one (rel 2.98e-4 vs CUTLASS 2.60e-4,
both deterministic; tests_lab/diag_h2_bitwise.py, 2026-10-02).
"""

from __future__ import annotations

import functools
import os
import statistics
import sys

import torch
import vllm._C  # noqa: F401
from torch.profiler import ProfilerActivity, profile

from vllm.model_executor.layers.quantization.sm70_fp8_tm import prepare

# (name, N, K, gated_silu): per-rank shapes at TP=2.
SHAPES = [
    ("gate_up", 2 * 8704, 5120, True),
    ("down", 5120, 8704, False),
    ("proj", 6144, 5120, False),
    ("o", 5120, 3072, False),
]
MS = [6499, 6500, 6592, 6600, 7000, 7333, 7999, 8000, 8192, 8193]
LO, HI = 6500, 8192
REPS = 10


def block_fp8(w):
    n, k = w.shape
    wf = w.float().reshape(n // 128, 128, k // 128, 128)
    s = wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (wf / s[:, None, :, None]).clamp(-448, 448).reshape(n, k)
    return q.to(torch.float8_e4m3fn), s.to(torch.bfloat16)


def set_cutlass(on: bool):
    os.environ["VLLM_SM70_FP8_PREFILL_CUTLASS"] = "1" if on else "0"


def kernels(fn):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return {e.key for e in p.key_averages() if e.device_time_total > 0}


def took_cutlass(names) -> bool:
    # 1Cat's kernel is a CUTLASS device-level GemmUniversal; cuBLAS's own
    # sm70 kernels are named cutlass_70_tensorop_*s884gemm*.
    return any("GemmUniversal" in n for n in names)


def time_ms(fn) -> float:
    ts = []
    for _ in range(REPS):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main() -> int:
    torch.manual_seed(0)
    fails = []
    totals = {}
    print(
        f"{'shape':8} {'M':>5} {'route':8} {'cut_ms':>8} {'cublas_ms':>9} "
        f"{'win%':>6} {'bitwise':>7} {'rel_vs_f32':>10} {'rel_cublas':>10}"
    )
    for name, n, k, gated in SHAPES:
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
        q, s = block_fp8(w)
        tw, ts, meta = prepare(q, s.float(), 128, False)
        k_ld, q_ld = int(meta[0].item()), int(meta[1].item())
        ws = torch.empty(n * k, device="cuda", dtype=torch.float16)
        deq = (
            q.to(torch.float32).reshape(n // 128, 128, k // 128, 128)
            * s.float()[:, None, :, None]
        ).reshape(n, k)
        out_n = n // 2 if gated else n
        for m in MS:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            out_c = torch.empty(m, out_n, device="cuda", dtype=torch.float16)
            out_b = torch.empty_like(out_c)

            op = torch.ops._C.fp8_gemm_sm70_prefill_dispatch_out
            args = (ws.data_ptr(), x, tw, ts, 128, k_ld, q_ld, gated, 256)
            run_c = functools.partial(op, out_c, *args)
            run_b = functools.partial(op, out_b, *args)

            set_cutlass(True)
            names_c = kernels(run_c)
            t_c = time_ms(run_c)
            run_c()
            set_cutlass(False)
            names_b = kernels(run_b)
            t_b = time_ms(run_b)
            run_b()
            torch.cuda.synchronize()

            # gate_up output is silu(gate) * up in 1Cat's interleaved layout;
            # bitwise vs cuBLAS is the check there, no FP32 reference.
            rel = rel_b = float("nan")
            if not gated:
                ref = x.float() @ deq.t()
                rel = ((out_c.float() - ref).norm() / ref.norm()).item()
                rel_b = ((out_b.float() - ref).norm() / ref.norm()).item()
                del ref
            bitwise = torch.equal(out_c, out_b)
            in_window = LO <= m <= HI
            route = "cutlass" if took_cutlass(names_c) else "cublas"
            if took_cutlass(names_b):
                fails.append(f"{name} M={m}: CUTLASS=0 still ran CUTLASS")
            if in_window and route != "cutlass":
                fails.append(f"{name} M={m}: expected CUTLASS, got cuBLAS")
            if not in_window and route != "cublas":
                fails.append(f"{name} M={m}: expected cuBLAS, got CUTLASS")
            if gated and not bitwise:
                d = (out_c.float() - out_b.float()).abs().max().item()
                fails.append(f"{name} M={m}: not bitwise (max diff {d:.3e})")
            if not gated and rel > 1.05 * rel_b:
                fails.append(
                    f"{name} M={m}: CUTLASS rel {rel:.3e} > 1.05 x cuBLAS {rel_b:.3e}"
                )
            win = 100.0 * (t_b - t_c) / t_b
            totals.setdefault(m, [0.0, 0.0])
            totals[m][0] += t_c
            totals[m][1] += t_b
            print(
                f"{name:8} {m:5d} {route:8} {t_c:8.3f} {t_b:9.3f} {win:6.1f} "
                f"{str(bitwise):>7} {rel:10.2e} {rel_b:10.2e}",
                flush=True,
            )
            del x, out_c, out_b
        del w, q, s, tw, ts, ws, deq
        torch.cuda.empty_cache()
    print("\nper-M total over the 4 GEMMs (one layer, one chunk):")
    for m, (c, b) in totals.items():
        print(
            f"  M={m:5d} cutlass-allowed {c:7.3f} ms  cublas {b:7.3f} ms  "
            f"win {100 * (b - c) / b:5.1f}%"
        )
    if fails:
        print("\nFAIL")
        for f in fails:
            print("  " + f)
        return 1
    print("\nPASS H2 gate: CUTLASS exactly on [6500, 8192], accuracy >= cuBLAS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

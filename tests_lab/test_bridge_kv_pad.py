#!/usr/bin/env python3
"""FP8-bridge tail chunks: padded dense Split-D vs today's BM32 fallback.

The last prefill chunk of a request (Q = remainder, KV = total length) went to
flash_attn_prefill_paged -> BM32 unless KV % 32 == 0, Q % 64 == 0 and
Q >= 1024 (nsys 2026-09-28: ~280 ms/GPU per request). The backend now pads Q
and K/V exactly (_run_fp8_bridge_padded_splitd). For tail shapes seen in
production this checks, per shape: the padded path is taken, is finite with
NaN poison in the bridge buffer past seq_len, matches an FP32 reference at
least as well as BM32 does, and how long each takes.

usage: PYTHONPATH=<graft> python tests_lab/test_bridge_kv_pad.py [--tp 2]
"""

import argparse
import math
import sys
import time
from types import SimpleNamespace

import torch

from vllm.v1.attention.backends import flash_attn_v100 as fav
from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401  (loads ops)

D, SCALE, PAGE, GQA = 256, 0.0625, 784, 6


def timeit(fn, iters=5):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def reference_rows(q, k, v, rows):
    """FP32 causal attention, bottom-right aligned, on the given query rows."""
    Q, KV, hkv = q.shape[1], k.shape[0], k.shape[1]
    out = []
    for r in rows.tolist():
        lim = KV - Q + r + 1
        qs = q[0, r].float().view(hkv, GQA, D)
        s = torch.einsum("hgd,khd->hgk", qs, k[:lim].float()) * SCALE
        out.append(torch.einsum("hgk,khd->hgd", s.softmax(-1), v[:lim].float()).reshape(-1, D))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    args = ap.parse_args()
    hkv = max(1, 4 // args.tp)
    hq = hkv * GQA
    from flash_attn_v100 import flash_attn_prefill_paged

    impl = SimpleNamespace(scale=SCALE)
    padded_fn = fav.FlashAttnV100Impl._run_fp8_bridge_padded_splitd
    # (Q, KV): traced tails (27.5k cold / prefix hit / 82.7k), short new
    # turns after a cached prefix, a full chunk with odd KV, and shapes that
    # must decline (already eligible; Q too large for KV).
    cases = [(1181, 27549), (1187, 27555), (3586, 82690), (40, 26408),
             (200, 30001), (520, 30001), (777, 4000), (6592, 13190),
             (6592, 13184), (1100, 1100)]
    min_q = fav.envs.VLLM_FLASH_V100_BRIDGE_KV_PAD_MIN_Q
    fails = 0
    print(f"TP={args.tp} Hq={hq} Hkv={hkv}")
    for Q, KV in cases:
        torch.manual_seed(0)
        q = torch.randn(1, Q, hq, D, device="cuda", dtype=torch.float16)
        nblk = -(-KV // PAGE)
        kp = torch.randn(nblk * PAGE, hkv, D, device="cuda", dtype=torch.float16)
        vp = torch.randn_like(kp)
        kp[KV:] = float("nan")  # stale bridge contents past seq_len
        vp[KV:] = float("nan")
        kp_raw_nan = kp.clone()
        vp_raw_nan = vp.clone()
        kp[KV:] = 0  # what _run_fp8_prefill_bridge now does up to the page end
        vp[KV:] = 0
        k, v = kp[:KV].clone(), vp[:KV].clone()
        kpp, vpp = kp.view(nblk, PAGE, hkv, D), vp.view(nblk, PAGE, hkv, D)
        bt = torch.arange(nblk, device="cuda", dtype=torch.int32).unsqueeze(0)
        sl = torch.tensor([KV], device="cuda", dtype=torch.int32)
        rows = torch.tensor(sorted({0, 1, Q // 2, Q - 2, Q - 1}), device="cuda")
        ref = reference_rows(q, k, v, rows)

        def old():
            return flash_attn_prefill_paged(q, kpp, vpp, bt, sl, softmax_scale=SCALE)

        out = torch.empty_like(q)

        expect_decline = Q < min_q or (Q % 64 == 0 and KV % 32 == 0) or Q > KV
        # The padded path must not depend on the zeroing above: poison again.
        kp_pad = kp_raw_nan.view(nblk, PAGE, hkv, D)
        vp_pad = vp_raw_nan.view(nblk, PAGE, hkv, D)

        def new():
            return padded_fn(impl, query=q, key_out=kp_pad, value_out=vp_pad,
                             seq_len=KV, causal=True, window_size=(-1, -1), out=out)

        o_old = old()
        o_new = new()
        torch.cuda.synchronize()

        def err(o):
            got = o[0, rows].float()
            return ((got - ref).norm() / ref.norm()).item()

        e_old = err(o_old)
        if o_new is None:
            ok = expect_decline and not math.isnan(e_old)
            print(f"Q={Q:5d} KV={KV:6d} padded DECLINED (expected={expect_decline}) "
                  f"bm32 relL2={e_old:.2e}  {'PASS' if ok else 'FAIL'}", flush=True)
            fails += not ok
            continue
        finite = bool(torch.isfinite(o_new).all())
        e_new = err(o_new)
        t_old, t_new = timeit(old), timeit(new)
        ok = (finite and not expect_decline and not math.isnan(e_old)
              and e_new <= max(2 * e_old, 1e-3))
        fails += not ok
        print(f"Q={Q:5d} KV={KV:6d} bm32 {t_old * 1e3:7.2f} ms relL2={e_old:.2e} | "
              f"padded {t_new * 1e3:7.2f} ms relL2={e_new:.2e} finite={finite} "
              f"x{t_old / t_new:4.1f}  {'PASS' if ok else 'FAIL'}", flush=True)
    print(f"bridge kv pad: {len(cases) - fails}/{len(cases)} PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

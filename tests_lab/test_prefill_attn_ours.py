#!/usr/bin/env python3
"""Correctness of tetnic's own SM70 prefill attention (2026-10-02).

Design: progress-reports/2026-10-02-prefill-attention-kernel-design.md §5.
Runs next to production under a VRAM cap (maintainer, 2026-10-02).

Checks per case, against an FP32 reference on sampled query rows (CPU):
  - max abs error at Split-D's level (gate 2e-3 on unit-variance inputs;
    Split-D measures ~1e-5..1e-4 on these),
  - no NaN/inf in the whole output,
  - bitwise determinism across two runs.
--million runs 1M-token contexts (GPU window only). Cases cover the production chunk (Q 6592 = 4 pages of 1648), first chunk
(KV == Q), tail chunks (Q not a multiple of 64), long KV, GQA groups for
TP 1/2/4 (G = 6) and other groups (3, 1), causal on/off, and adversarial
magnitudes (large logits, the overflow mode of approximate kernels).

usage: PYTHONPATH=<graft> python tests_lab/test_prefill_attn_ours.py
       [--cap-mib 700] [--device 0] [--quick]
"""

import argparse
import sys

import torch

D = 256


def reference_rows(q, k, v, rows, scale, causal):
    q, k, v = q.cpu().float(), k.cpu().float(), v.cpu().float()
    lq, lk, hq, hkv = q.shape[0], k.shape[0], q.shape[1], k.shape[1]
    g = hq // hkv
    out = []
    for r in rows:
        lim = lk - lq + r + 1 if causal else lk
        qs = q[r].view(hkv, g, D)
        s = torch.einsum("hgd,khd->hgk", qs, k[:lim]) * scale
        out.append(torch.einsum("hgk,khd->hgd", s.softmax(-1), v[:lim]).reshape(hq, D))
    return torch.stack(out)


def run_case(fwd, dev, lq, lk, hq, hkv, causal, mag, gen, scale=0.0625):
    # fp16 directly: an fp32 intermediate at 262k KV would exceed the cap
    h = dict(device=dev, generator=gen, dtype=torch.float16)
    q = torch.randn(lq, hq, D, **h).mul_(mag)
    k = torch.randn(lk, hkv, D, **h).mul_(mag)
    v = torch.randn(lk, hkv, D, **h)
    out = torch.empty_like(q)
    fwd(q, k, v, out, scale, causal)
    out2 = torch.empty_like(q)
    fwd(q, k, v, out2, scale, causal)
    torch.cuda.synchronize()
    rows = sorted({0, lq // 2, lq - 1,
                   *torch.randint(0, lq, (5,), generator=gen, device=dev).tolist()})
    ref = reference_rows(q, k, v, rows, scale, causal)
    err = (out[rows].float().cpu() - ref).abs().max().item()
    finite = bool(torch.isfinite(out).all().item())
    same = bool(torch.equal(out, out2))
    return err, finite, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-mib", type=int, default=700)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--impl", default="v1", choices=["v1", "v2"])
    ap.add_argument("--million", action="store_true",
                    help="only the 1M-token cases (needs ~4.5 GB: GPU window)")
    args = ap.parse_args()
    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(args.cap_mib * 2**20 / total, dev)
    import vllm._prefill_attn_sm70_C as ext
    fwd = ext.prefill_attn_v2_fwd if args.impl == "v2" else ext.prefill_attn_fwd
    print(f"impl {args.impl}", flush=True)

    gen = torch.Generator(device=dev).manual_seed(1)
    cases = [
        # (lq, lk, hq, hkv, causal, magnitude)
        (1, 1, 12, 2, True, 1.0),
        (63, 63, 12, 2, True, 1.0),
        (64, 64, 12, 2, True, 1.0),
        (100, 1000, 12, 2, True, 1.0),
        (1648, 1648, 12, 2, True, 1.0),
        (1648, 1649, 12, 2, True, 1.0),
        (6592, 6592, 12, 2, True, 1.0),       # first production chunk
        (6592, 13184, 12, 2, True, 1.0),      # second chunk
        (777, 13961, 12, 2, True, 1.0),       # tail chunk
        (6592, 13184, 24, 4, True, 1.0),      # TP=1 shape
        (6592, 13184, 6, 1, True, 1.0),       # TP=4 shape
        (2000, 5000, 12, 4, True, 1.0),       # G = 3
        (2000, 5000, 8, 8, True, 1.0),        # MHA
        (2000, 5000, 12, 2, False, 1.0),      # non-causal
        (2000, 5000, 12, 2, True, 4.0),       # large logits (|s| ~ 16x)
        (2000, 5000, 12, 2, True, 8.0),       # very large logits
    ]
    if not args.quick:
        cases += [
            (6592, 32960, 12, 2, True, 1.0),
            (6592, 131840, 12, 2, True, 1.0),
            (3001, 262144, 12, 2, True, 1.0),  # longest context, odd Q
        ]
    if args.million:
        # Qwen3.x supports up to 1M tokens; K/V alone are 2 GB here, so this
        # runs only with production down (cap raised by the caller).
        cases = [
            (6592, 1048576, 12, 2, True, 1.0),   # TP=2 shape
            (777, 1048576, 6, 1, True, 1.0),     # TP=4 shape, tail chunk
            (64, 1048576, 64, 8, True, 1.0),     # Hkv 8: past 2^31 elements
        ]
    gate = 2e-3
    failed = 0
    for lq, lk, hq, hkv, causal, mag in cases:
        err, finite, same = run_case(fwd, dev, lq, lk, hq, hkv, causal, mag, gen)
        ok = err < gate and finite and same
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} Lq {lq:5d} Lk {lk:6d} Hq {hq:2d} Hkv {hkv} "
              f"causal {int(causal)} mag {mag:3.1f}: max_err {err:.2e} "
              f"finite {finite} deterministic {same}", flush=True)
        torch.cuda.empty_cache()
    print(f"{len(cases) - failed}/{len(cases)} passed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

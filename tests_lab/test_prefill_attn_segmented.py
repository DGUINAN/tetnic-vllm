#!/usr/bin/env python3
"""Segmented mode of tetnic's v2 prefill attention (2026-10-02).

The bounded FP8 bridge feeds the kernel one KV segment at a time and carries
the exact fp32 softmax state (m, l, unnormalized O) between calls. Checks:
  - segment size a multiple of 128 (the kernel's KV tile): output BITWISE
    equal to one unsegmented call (same arithmetic sequence);
  - other segment sizes: equal to fp16 rounding (gate 2e-3);
  - causal and non-causal, GQA groups 6 / 3 / 1, a segment that lies past
    some rows' causal limit.
Runs next to production under a 700 MiB cap.

usage: PYTHONPATH=<graft> python tests_lab/test_prefill_attn_segmented.py
"""
import sys

import torch

D = 256


def segmented(ext, q, k, v, scale, causal, seg):
    lq, hq = q.shape[0], q.shape[1]
    lk = k.shape[0]
    dev = q.device
    st_m = torch.empty(lq, hq, device=dev, dtype=torch.float32)
    st_l = torch.empty_like(st_m)
    st_o = torch.empty(lq, hq, D, device=dev, dtype=torch.float32)
    out = torch.empty_like(q)
    starts = list(range(0, lk, seg))
    for i, s0 in enumerate(starts):
        s1 = min(lk, s0 + seg)
        ext.prefill_attn_v2_seg(
            q, k[s0:s1].contiguous(), v[s0:s1].contiguous(), out, scale, causal,
            s0, lk, st_m, st_l, st_o, i == 0, i == len(starts) - 1)
    return out


def main():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(700 * 2**20 / total, dev)
    import vllm._prefill_attn_sm70_C as ext

    gen = torch.Generator(device=dev).manual_seed(5)
    h = dict(device=dev, generator=gen, dtype=torch.float16)
    cases = [
        # lq, lk, hq, hkv, causal, segment, bitwise expected
        (6592, 33000, 12, 2, True, 8192, True),
        (6592, 33000, 12, 2, True, 4096, True),
        (6592, 33000, 12, 2, True, 5000, False),
        (777, 20000, 6, 1, True, 1024, True),
        (2000, 9000, 12, 4, True, 2048, True),
        (2000, 9000, 8, 8, False, 3000, False),
        (6592, 6592, 12, 2, True, 1648, False),
    ]
    failed = 0
    for lq, lk, hq, hkv, causal, seg, bitwise in cases:
        q = torch.randn(lq, hq, D, **h)
        k = torch.randn(lk, hkv, D, **h)
        v = torch.randn(lk, hkv, D, **h)
        full = torch.empty_like(q)
        ext.prefill_attn_v2_fwd(q, k, v, full, 0.0625, causal)
        got = segmented(ext, q, k, v, 0.0625, causal, seg)
        torch.cuda.synchronize()
        diff = (full.float() - got.float()).abs().max().item()
        same = torch.equal(full, got)
        ok = torch.isfinite(got).all().item() and (same if bitwise else diff < 2e-3)
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} Lq {lq} Lk {lk} Hq {hq} Hkv {hkv} "
              f"causal {int(causal)} seg {seg}: max|diff| {diff:.2e} bitwise {same} "
              f"(expected bitwise {bitwise})", flush=True)
        torch.cuda.empty_cache()
    print(f"{len(cases) - failed}/{len(cases)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

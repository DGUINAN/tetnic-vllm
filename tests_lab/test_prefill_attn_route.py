#!/usr/bin/env python3
"""VLLM_SM70_PREFILL_ATTN routing in flash_attn_v100 (2026-10-02).

Calls the real dispatch (_try_sm70_fa2_d256_prefill) with dense causal
inputs, once with the default (Split-D) and once with
VLLM_SM70_PREFILL_ATTN=tetnic, and checks that the tetnic route ran and
that both outputs agree to fp16 rounding. Runs next to production under a
700 MiB cap.

usage: PYTHONPATH=<graft> python tests_lab/test_prefill_attn_route.py
"""

import os
import sys

import torch

D = 256


def main():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(700 * 2**20 / total, dev)
    import vllm.envs as envs
    import vllm.v1.attention.backends.flash_attn_v100 as fa

    failed = 0
    for lq, lk in [(6592, 6592), (6592, 13184), (1600, 8000)]:
        h = dict(device=dev, dtype=torch.float16)
        q = torch.randn(1, lq, 12, D, **h)
        k = torch.randn(1, lk, 2, D, **h)
        v = torch.randn(1, lk, 2, D, **h)
        cu_q = torch.tensor([0, lq], dtype=torch.int32, device=dev)
        cu_k = torch.tensor([0, lk], dtype=torch.int32, device=dev)
        outs = {}
        for impl in ("splitd", "tetnic"):
            os.environ["VLLM_SM70_PREFILL_ATTN"] = impl
            envs.__dict__.pop("VLLM_SM70_PREFILL_ATTN", None)
            o = torch.empty_like(q)
            r = fa._try_sm70_fa2_d256_prefill(
                q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=lq, max_seqlen_k=lk, softmax_scale=0.0625,
                causal=True, window_size=(-1, -1), out=o)
            outs[impl] = None if r is None else r.clone()
        ok = outs["splitd"] is not None and outs["tetnic"] is not None
        diff = float("nan")
        if ok:
            diff = (outs["splitd"].float() - outs["tetnic"].float()).abs().max().item()
            ok = diff < 2e-3
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} Lq {lq} Lk {lk}: splitd vs tetnic "
              f"max |diff| {diff:.2e}", flush=True)
    print(f"route log: {fa._tetnic_prefill_attn_logged}", flush=True)
    sys.exit(1 if failed or not fa._tetnic_prefill_attn_logged else 0)


if __name__ == "__main__":
    main()

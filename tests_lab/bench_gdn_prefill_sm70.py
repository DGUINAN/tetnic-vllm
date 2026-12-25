#!/usr/bin/env python3
"""GDN chunked prefill on V100: which implementation to keep (2026-09-27).

  A  tetnic: FLA pipeline with the WMMA chunk_h + chunk_o kernels
  B  1Cat FlashQLA SM70 TileLang (fused state passing + output), optional
     intra-card context parallel (auto_cp) for long single sequences
  C  FLA pipeline, all Triton (reference)

Per-GPU shape at TP=2 for Qwen3.8-27B: 24 value heads, 8 key heads, K=V=128.
Reports time per call and max |diff| of o and the final state vs C.
Needs tilelang in the venv and the 1Cat clone (~/src/1cat-main, appended to
sys.path so `vllm` still resolves to this tree).

usage: python tests_lab/bench_gdn_prefill_sm70.py
"""

import os
import sys
import time

import torch

sys.path.append(os.path.expanduser("~/src/1cat-main"))

from vllm.third_party.flash_linear_attention.ops import chunk_delta_h as mh  # noqa: E402
from vllm.third_party.flash_linear_attention.ops import chunk_o as mo  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.chunk import (  # noqa: E402
    chunk_gated_delta_rule_fwd,
)
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd  # noqa: E402

H, HG, K, V = 24, 8, 128, 128
DEV = "cuda"


def inputs(T, seed=0):
    torch.manual_seed(seed)
    q = l2norm_fwd(torch.randn(1, T, HG, K, device=DEV, dtype=torch.float16))
    k = l2norm_fwd(torch.randn(1, T, HG, K, device=DEV, dtype=torch.float16))
    v = torch.randn(1, T, H, V, device=DEV, dtype=torch.float16) * 0.5
    beta = torch.rand(1, T, H, device=DEV, dtype=torch.float16).sigmoid()
    g = -torch.nn.functional.softplus(
        torch.randn(1, T, H, device=DEV, dtype=torch.float32) - 3.0
    )
    h0 = torch.randn(1, H, V, K, device=DEV, dtype=torch.float32) * 0.1
    cu = torch.tensor([0, T], dtype=torch.int32, device=DEV)
    return q, k, v, g, beta, h0, cu


def run_fla(q, k, v, g, beta, h0, cu, cuda):
    import vllm._gdn_chunk_sm70_C as ext

    mh._SM70_CHUNK_H = ext if cuda else False
    mo._SM70_CHUNK_O = ext if cuda else False
    out = chunk_gated_delta_rule_fwd(
        q=q, k=k, v=v, g=g, beta=beta, scale=K ** -0.5,
        initial_state=h0.clone(), output_final_state=True, cu_seqlens=cu,
    )
    # (g, o, A, final_state, ...) varies by version: take o and final state.
    o = next(t for t in out if torch.is_tensor(t) and t.shape == v.shape)
    ht = next(t for t in out if torch.is_tensor(t) and t.shape == h0.shape)
    return o, ht


def run_tilelang(q, k, v, g, beta, h0, cu, auto_cp):
    from flash_qla.ops.gated_delta_rule.chunk import (
        chunk_gated_delta_rule_fwd_sm70_tilelang,
    )

    _, _, o, _, ht = chunk_gated_delta_rule_fwd_sm70_tilelang(
        q=q, k=k, v=v, g=g, beta=beta, scale=K ** -0.5,
        initial_state=h0.clone(), cu_seqlens=cu.long(), output_final_state=True,
        output_h=False, auto_cp=auto_cp, state_layout_vlk=True,
    )
    return o, ht


def timeit(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    print(f"GDN prefill per GPU: H={H} Hg={HG} K=V={K}")
    for T in (2048, 16384):
        args = inputs(T)
        ref_o, ref_h = run_fla(*args, cuda=False)
        rows = [("C fla triton", lambda: run_fla(*args, cuda=False))]
        rows.append(("A tetnic wmma", lambda: run_fla(*args, cuda=True)))
        rows.append(("B 1cat tilelang", lambda: run_tilelang(*args, auto_cp=False)))
        if T >= 8192:
            rows.append(("B 1cat tilelang+cp", lambda: run_tilelang(*args, auto_cp=True)))
        for name, fn in rows:
            try:
                o, ht = fn()
                do = (o.float() - ref_o.float()).abs().max().item()
                dh = (ht.float() - ref_h.float()).abs().max().item()
                ms = timeit(fn)
                print(f"T={T:6d} {name:20s} {ms:8.2f} ms  max|do|={do:.2e} "
                      f"max|dh|={dh:.2e}", flush=True)
            except Exception as e:  # report and continue
                print(f"T={T:6d} {name:20s} FAILED: {type(e).__name__}: {e}"[:300],
                      flush=True)


if __name__ == "__main__":
    main()

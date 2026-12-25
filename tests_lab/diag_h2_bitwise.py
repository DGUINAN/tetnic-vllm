#!/usr/bin/env python3
"""H2 follow-up: why `down` M=7333 was not bitwise CUTLASS vs cuBLAS.

For the down shape and a few M, over 3 seeds: is each path deterministic
(run twice, compare to itself), how many elements differ between paths and
in which rows, and the error of BOTH paths vs an FP32 reference.
Usage: PYTHONPATH=<tree> python tests_lab/diag_h2_bitwise.py (server down).
"""
import functools
import sys

import torch

sys.path.insert(0, "tests_lab")
from test_h2_cutlass_gate import block_fp8, prepare, set_cutlass  # noqa: E402

N, K = 5120, 8704
op = torch.ops._C.fp8_gemm_sm70_prefill_dispatch_out
for seed in range(3):
    torch.manual_seed(seed)
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.02
    q, s = block_fp8(w)
    tw, ts, meta = prepare(q, s.float(), 128, False)
    k_ld, q_ld = int(meta[0].item()), int(meta[1].item())
    ws = torch.empty(N * K, device="cuda", dtype=torch.float16)
    deq = (q.to(torch.float32).reshape(N // 128, 128, K // 128, 128)
           * s.float()[:, None, :, None]).reshape(N, K)
    for m in (6592, 7000, 7333, 7999, 8000):
        x = torch.randn(m, K, device="cuda", dtype=torch.float16)
        outs = {}
        for tag, cut in (("c1", True), ("c2", True), ("b1", False), ("b2", False)):
            o = torch.empty(m, N, device="cuda", dtype=torch.float16)
            set_cutlass(cut)
            op(o, ws.data_ptr(), x, tw, ts, 128, k_ld, q_ld, False, 256)
            torch.cuda.synchronize()
            outs[tag] = o
        ref = x.float() @ deq.t()
        rel = lambda o: ((o.float() - ref).norm() / ref.norm()).item()
        diff = outs["c1"] != outs["b1"]
        rows = diff.any(1).nonzero().flatten()
        print(f"seed {seed} M {m}: c_det {torch.equal(outs['c1'], outs['c2'])} "
              f"b_det {torch.equal(outs['b1'], outs['b2'])} ndiff {int(diff.sum())} "
              f"rows {rows[:6].tolist()}{'...' if len(rows) > 6 else ''} "
              f"rel_c {rel(outs['c1']):.4e} rel_b {rel(outs['b1']):.4e}", flush=True)
        del x, outs, ref
    del w, q, s, tw, ts, ws, deq
    torch.cuda.empty_cache()
print("diag done")

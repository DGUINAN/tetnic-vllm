#!/usr/bin/env python3
"""Grouped-long shape gate: TP=2 Hq=12 must not fire; TP=4 Hq=6 may.

Does not launch the kernel. Leftover-safe. No production bounce.
"""
from __future__ import annotations

import torch

from vllm.v1.attention.backends.flash_attn_v100 import _try_grouped_long_decode


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    q_tp2 = torch.empty(8, 12, 256)
    k = torch.empty(2, 1648, 1, 256)
    out = torch.empty_like(q_tp2)
    table = torch.zeros(8, 2, dtype=torch.int32)
    lens = torch.ones(8, dtype=torch.int32)
    if _try_grouped_long_decode(
        q_tp2, k, k, table, lens, out=out, softmax_scale=0.06, k_scale=1.0, v_scale=1.0
    ):
        return _fail("TP=2 Hq=12 must not take grouped-long")
    q_tp4 = torch.empty(8, 6, 256)
    if _try_grouped_long_decode(
        q_tp4, k, k, table, lens, out=out[:8], softmax_scale=0.06, k_scale=1.0, v_scale=1.0
    ):
        return _fail("CPU tensors must not take CUDA grouped-long")
    print("PASS grouped-long gate skips TP=2 and CPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

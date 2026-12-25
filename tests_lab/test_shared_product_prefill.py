#!/usr/bin/env python3
"""shared_product_prefill against an fp32 reference, and timed against the paged
FlashAttention kernel: PYTHONPATH=<tree> python tests_lab/test_shared_product_prefill.py"""
import time

import torch

from vllm.v1.attention.ops.shared_product_prefill import shared_product_prefill

DEV = "cuda" if torch.cuda.is_available() else "cpu"
PAGE, KV, H, D = 64, 2, 32, 128
SCALE = D**-0.5


def reference(q, k, v, table, seq_len, left):
    t = q.shape[0]
    index = table[: -(-seq_len // PAGE)].long()
    keys, values = (c[index].flatten(0, 1)[:seq_len].float() for c in (k, v))
    pos, qpos = torch.arange(seq_len, device=DEV), torch.arange(seq_len - t, seq_len, device=DEV)
    hide = pos[None] > qpos[:, None]
    if left >= 0:
        hide |= pos[None] < qpos[:, None] - left
    out = []
    for h in range(H):
        s = q[:, h].float() * SCALE @ keys[:, h * KV // H].T
        out.append(s.masked_fill(hide, float("-inf")).softmax(-1) @ values[:, h * KV // H])
    return torch.stack(out, 1)


def main():
    torch.manual_seed(0)
    blocks = 1200 if DEV == "cuda" else 160
    k, v = (torch.randn(blocks, PAGE, KV, D, device=DEV).half() for _ in range(2))
    dtype = torch.float16 if DEV == "cuda" else torch.float32
    k, v = k.to(dtype), v.to(dtype)
    sizes = [(9, 9), (17, 2049), (300, 2500), (1000, 5000), (257, 2304), (64, 2047)]
    if DEV == "cuda":
        sizes += [(4096, 8192), (4096, 46001), (700, 46001), (4096, 70000)]
    worst = 0.0
    for t, n in sizes:
        table = torch.randperm(blocks, device=DEV)[:1100].int()
        q = (torch.randn(t, H, D, device=DEV) * 2).to(dtype)
        for left in (-1, 2047):
            out = torch.full_like(q, 7)
            run = lambda: shared_product_prefill(q, k, v, table, n, SCALE, out, left)
            run()
            error = (out - reference(q, k, v, table, n, left)).abs().max().item()
            worst = max(worst, error)
            line = f"{t:5} new of {n:6} window {left:5}: error {error:.1e}"
            if DEV == "cuda":
                from flash_attn_v100 import flash_attn_prefill_paged

                lens = torch.tensor([n], device=DEV, dtype=torch.int32)
                window = (left, 0) if left >= 0 else (-1, -1)
                old = lambda: flash_attn_prefill_paged(
                    q[None], k, v, table[None], lens, softmax_scale=SCALE,
                    kv_cache_dtype="auto", k_scale=1.0, v_scale=1.0, causal=True,
                    window_size=window)
                times = []
                for f in (old, run):
                    f(), torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(3):
                        f()
                    torch.cuda.synchronize()
                    times.append((time.time() - t0) / 3e-3)
                line += f"; kernel {times[0]:6.1f} ms -> {times[1]:6.1f} ms"
                line += f" (kernel's own error {(old()[0] - reference(q, k, v, table, n, left)).abs().max().item():.1e})"
            print(line, flush=True)
    print("WORST", worst)
    assert worst < (1e-2 if DEV == "cuda" else 1e-4)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""GDN verifier update tiles (1Cat #1291 intent), 2026-11-01.

Times fused_sigmoid_gating_delta_rule_update in prod's recover-state spec
shape (store_states=False, h0_state_indices, cu_seqlens; 8 tokens per
request) for N = 1..4 requests and each tile choice, and checks every tile
against the default tile's output (same math, different tiling).

Qwen3.8-27B GDN per GPU at TP=2: 8 key heads, 24 value heads, K = V = 128.
Small: a few MiB of GPU memory, fine next to production.

usage: PYTHONPATH=<tree> python tests_lab/bench_gdn_update_tile.py [--tp 2]
"""

import argparse
import time

import torch

import vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating as fsg

TILES = [None, "auto", (32, 1), (16, 1), (8, 1), (4, 1), (8, 2), (16, 2)]


def run(n, h, hv, dev, tile, iters=200):
    torch.manual_seed(0)
    t = 8 * n
    q = torch.randn(1, t, h, 128, dtype=torch.float16, device=dev)
    k = torch.randn(1, t, h, 128, dtype=torch.float16, device=dev)
    v = torch.randn(1, t, hv, 128, dtype=torch.float16, device=dev)
    a = torch.randn(1, t, hv, dtype=torch.float16, device=dev)
    b = torch.randn(1, t, hv, dtype=torch.float16, device=dev)
    a_log = torch.randn(hv, dtype=torch.float32, device=dev)
    dt_bias = torch.randn(hv, dtype=torch.float32, device=dev)
    state = torch.randn(n + 4, hv, 128, 128, dtype=torch.float32, device=dev) * 0.01
    cu = torch.arange(0, t + 1, 8, dtype=torch.int32, device=dev)
    idx = torch.arange(2, 2 + n, dtype=torch.int32, device=dev)
    fsg._UPDATE_TILE = tile

    def call():
        return fsg.fused_sigmoid_gating_delta_rule_update(
            A_log=a_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
            initial_state=state, inplace_final_state=True, cu_seqlens=cu,
            h0_state_indices=idx, store_states=False,
            use_qk_l2norm_in_kernel=True)[0]

    out = call().clone()  # also compiles this tile before capture
    torch.cuda.synchronize()
    # Prod replays this inside CUDA graphs: time graph replays so host and
    # launch overhead (~130 us/call eager) do not hide the kernel.
    reps = 20
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            call()
    g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters // reps):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (iters // reps * reps) * 1e6, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    args = ap.parse_args()
    h, hv = 16 // args.tp, 48 // args.tp
    dev = torch.device("cuda")
    print(f"TP={args.tp}: H={h} HV={hv} K=V=128, 8 tokens/request")
    print(f"{'N':>2} {'tile':>8} {'us/call':>8} {'vs default':>10} {'max |diff|':>11}")
    for n in (1, 2, 3, 4):
        base, ref = run(n, h, hv, dev, None)
        for tile in TILES:
            us, out = (base, ref) if tile is None else run(n, h, hv, dev, tile)
            name = "default" if tile is None else (tile if isinstance(tile, str) else f"{tile[0]}x{tile[1]}w")
            print(f"{n:>2} {name:>8} {us:8.1f} {base / us:9.2f}x "
                  f"{(out.float() - ref.float()).abs().max().item():11.2e}")


if __name__ == "__main__":
    main()

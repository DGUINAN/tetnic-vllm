#!/usr/bin/env python3
"""Prefill attention baselines that run NEXT TO production (2026-10-02).

The maintainer allows small kernel tests on the spare VRAM while production
serves (~2.9 GB/GPU free), hard-capped. This times the kernels our own
prefill kernel must beat, at the production chunk shape (Q = 6592, TP=2:
Hq 12, Hkv 2, D 256):

  splitd   1Cat's exact dense Split-D (production today)
  ours     tetnic's own kernel (csrc/attention_sm70), when built
  sdpa_me  torch SDPA memory-efficient backend (xformers/CUTLASS FMHA, sm70);
           K/V are expanded to Hq heads, so it is limited to small KV

v37 and 79T are not run: they allocate raw scratch outside torch
(~870 MiB / ~3 GB) that the cap cannot bound.

Timings share the GPU with production and the keeper under the 150 W cap:
compare the kernels with each other (they are interleaved), not with
250 W numbers. Each kernel is checked against an FP32 reference on sampled
rows.

usage: PYTHONPATH=<graft> python tests_lab/bench_prefill_attn_baselines_capped.py
       [--cap-mib 700] [--kv 6592,13184,33000,132000] [--iters 5] [--device 0]
"""

import argparse
import time

import torch
import torch.nn.functional as F

from vllm.vllm_flash_attn import flash_attn_interface  # noqa: F401  (loads ops)

D, SCALE = 256, 0.0625
FA2 = torch.ops._vllm_fa2_C


def flops(q_len, kv_len, hq):
    return 4 * hq * D * (q_len * (kv_len - q_len) + q_len * (q_len + 1) / 2)


def reference_rows(q, k, v, rows, group):
    """FP32 on the CPU, so long KV stays inside the GPU cap."""
    q, k, v = q.cpu(), k.cpu(), v.cpu()
    q_len, kv_len, hkv = q.shape[1], k.shape[1], k.shape[2]
    out = []
    for r in rows:
        lim = kv_len - q_len + r + 1
        qs = q[0, r].float().view(hkv, group, D)
        ks, vs = k[0, :lim].float(), v[0, :lim].float()
        s = torch.einsum("hgd,khd->hgk", qs, ks) * SCALE
        out.append(torch.einsum("hgk,khd->hgd", s.softmax(-1), vs).reshape(-1, D))
    return torch.stack(out)


def timed(fn, iters):
    fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters / 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-mib", type=int, default=700)
    ap.add_argument("--q", type=int, default=6592)
    ap.add_argument("--kv", default="6592,13184,33000,132000")
    ap.add_argument("--hq", type=int, default=12)
    ap.add_argument("--hkv", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--sdpa-max-kv", type=int, default=13184)
    args = ap.parse_args()

    dev = torch.device("cuda", args.device)
    torch.cuda.set_device(dev)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(args.cap_mib * 2**20 / total, dev)
    group = args.hq // args.hkv
    gen = torch.Generator(device=dev).manual_seed(0)
    print(f"cap {args.cap_mib} MiB, Q {args.q}, Hq {args.hq}, Hkv {args.hkv}, "
          f"D {D}, device {args.device}", flush=True)

    for kv_len in [int(x) for x in args.kv.split(",")]:
        q = torch.randn(1, args.q, args.hq, D, device=dev, generator=gen,
                        dtype=torch.float16)
        k = torch.randn(1, kv_len, args.hkv, D, device=dev, generator=gen,
                        dtype=torch.float16)
        v = torch.randn_like(k)
        o = torch.empty_like(q)
        rows = sorted({0, args.q // 2, args.q - 1,
                       *torch.randint(0, args.q, (5,), generator=gen,
                                      device=dev).tolist()})
        ref = reference_rows(q, k, v, rows, group)

        def splitd():
            return FA2.sm70_d256_splitd_n32_dense_fwd(q, k, v, o, SCALE, True)

        runs = [("splitd", splitd)]
        try:
            import vllm._prefill_attn_sm70_C as ours_ext

            def ours():
                ours_ext.prefill_attn_fwd(q, k, v, o, SCALE, True)
                return o

            runs.append(("ours_v1", ours))

            def ours2():
                ours_ext.prefill_attn_v2_fwd(q, k, v, o, SCALE, True)
                return o

            runs.append(("ours_v2", ours2))
        except ImportError:
            pass
        if kv_len <= args.sdpa_max_kv:
            qt = q.transpose(1, 2)
            kt = k.repeat_interleave(group, dim=2).transpose(1, 2)
            vt = v.repeat_interleave(group, dim=2).transpose(1, 2)
            # bottom-right causal: query i sees keys [0, kv-q+i]
            mask = None
            if kv_len != args.q:
                mask = torch.ones(args.q, kv_len, dtype=torch.bool, device=dev)
                mask = mask.tril(kv_len - args.q)

            def sdpa_me():
                with torch.nn.attention.sdpa_kernel(
                        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
                    return F.scaled_dot_product_attention(
                        qt, kt, vt, attn_mask=mask, is_causal=mask is None,
                        scale=SCALE).transpose(1, 2)

            runs.append(("sdpa_me", sdpa_me))

        # Production and the keeper share the GPU, so single timings are
        # noisy (2026-10-02: a one-shot run showed +34% where ncu's isolated
        # kernel timer showed +7%). Alternate the kernels over several
        # rounds and keep each one's best round.
        best = {}
        for _ in range(args.rounds):
            for name, fn in runs:
                try:
                    t = timed(fn, args.iters)
                except torch.OutOfMemoryError:
                    continue
                best[name] = min(best.get(name, t), t)
        for name, fn in runs:
            try:
                if name not in best:
                    raise torch.OutOfMemoryError("over the cap")
                sec = best[name]
                res = fn()
                err = (res[0, rows].float().cpu().reshape(len(rows), -1, D)
                       - ref).abs().max().item()
                tf = flops(args.q, kv_len, args.hq) / sec / 1e12
                print(f"Q {args.q:5d} KV {kv_len:6d} {name:8s} {sec*1e3:8.2f} ms "
                      f"{tf:6.1f} TFLOPS  max_err {err:.2e}  "
                      f"peak {torch.cuda.max_memory_allocated(dev)/2**20:.0f} MiB",
                      flush=True)
            except torch.OutOfMemoryError:
                print(f"Q {args.q:5d} KV {kv_len:6d} {name:8s} skipped: over the cap",
                      flush=True)
        del q, k, v, o
        torch.cuda.empty_cache()
        time.sleep(1)


if __name__ == "__main__":
    main()

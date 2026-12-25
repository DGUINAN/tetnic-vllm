#!/usr/bin/env python3
"""SM70 fp16 / INT8 decode/verify kernel (sliding window, non-causal): correctness vs
an fp32 reference, plus timing vs vLLM's Triton unified_attention on the
DFlash2 draft shape (D=128, 16 q / 4 kv heads per GPU at TP=2, window 2048,
non-causal, q=8).

usage: PYTHONPATH=<tree> python tests_lab/test_sm70_fp16_decode.py [--bench] [--gpu N]
"""
import argparse
import random

import torch

from vllm.v1.attention.ops.sm70_fp16_decode import fp16_decode


def make_cache(num_blocks, block_size, nkv, D, dev, int8=False):
    """(key_cache, value_cache) as the kernel reads them, plus fp16 copies of
    the values it computes with (INT8: half(code * scale))."""
    if not int8:
        kv = (torch.randn(num_blocks, 2, block_size, nkv, D, device=dev) * 0.5).half()
        return kv[:, 0], kv[:, 1], kv[:, 0], kv[:, 1]
    # vLLM's packed int8_per_token_head layout, logical (blocks, H, N, 2*(D+4)),
    # viewed like TritonAttentionImpl._pth_key_value_caches.
    pad = 4
    raw = torch.zeros(num_blocks, block_size, nkv, 2 * (D + pad), dtype=torch.int8,
                      device=dev)
    logical = raw.transpose(1, 2)
    shape = (num_blocks, nkv, block_size)
    codes_k = torch.randint(-127, 128, (*shape, D), dtype=torch.int8, device=dev)
    codes_v = torch.randint(-127, 128, (*shape, D), dtype=torch.int8, device=dev)
    ks = torch.rand(*shape, device=dev) * 0.01 + 0.001
    vs = torch.rand(*shape, device=dev) * 0.01 + 0.001
    logical[..., :D] = codes_k
    logical[..., D:D + pad] = ks.unsqueeze(-1).view(torch.int8).view(*shape, 4)
    logical[..., D + pad:2 * D + pad] = codes_v
    logical[..., 2 * D + pad:] = vs.unsqueeze(-1).view(torch.int8).view(*shape, 4)
    key_cache, value_cache = logical.transpose(1, 2).split(D + pad, dim=-1)
    kf = (codes_k.float() * ks.unsqueeze(-1)).half().transpose(1, 2)
    vf = (codes_v.float() * vs.unsqueeze(-1)).half().transpose(1, 2)
    return key_cache, value_cache, kf, vf


def reference(q, kc, vc, block_table, seq_lens, qsl, scale, window, causal):
    out = torch.zeros_like(q, dtype=torch.float32)
    nkv, D = kc.shape[2], kc.shape[3]
    G = q.shape[1] // nkv
    for b in range(len(seq_lens)):
        q0, q1, L = qsl[b], qsl[b + 1], seq_lens[b]
        if q1 == q0:
            continue
        bs = kc.shape[1]
        blocks = block_table[b, :(L + bs - 1) // bs].long()
        ql = q1 - q0
        pos = torch.arange(L, device=q.device)
        qpos = (L - ql) + torch.arange(ql, device=q.device)
        dist = qpos[:, None] - pos[None, :]
        mask = torch.zeros_like(dist, dtype=torch.bool)
        if causal:
            mask |= dist < 0
        if window > 0:
            mask |= dist.abs() >= window
        for h in range(nkv):
            k = kc[blocks, :, h].reshape(-1, D)[:L].float()
            v = vc[blocks, :, h].reshape(-1, D)[:L].float()
            qq = q[q0:q1, h * G:(h + 1) * G].float().transpose(0, 1)
            s = (qq @ k.T * scale).masked_fill(mask[None], float("-inf"))
            out[q0:q1, h * G:(h + 1) * G] = (s.softmax(-1) @ v).transpose(0, 1)
    return out


def case(seq_lens, q_lens, nkv, G, D, block_size, window, causal, int8, dev, rng):
    B = len(seq_lens)
    nbs = [(L + block_size - 1) // block_size for L in seq_lens]
    num_blocks = sum(nbs) + 3
    kc, vc, kf, vf = make_cache(num_blocks, block_size, nkv, D, dev, int8)
    perm = list(range(num_blocks))
    rng.shuffle(perm)
    bt = torch.zeros(B, max(nbs), dtype=torch.int32)
    i = 0
    for b, n in enumerate(nbs):
        for j in range(n):
            bt[b, j] = perm[i]
            i += 1
    bt = bt.to(dev)
    qsl = [0]
    for ql in q_lens:
        qsl.append(qsl[-1] + ql)
    q = (torch.randn(qsl[-1], nkv * G, D, device=dev) * 0.5).half()
    out = torch.full_like(q, float("nan"))
    scale = D ** -0.5
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    qs = torch.tensor(qsl, dtype=torch.int32, device=dev)
    fp16_decode(q, kc, vc, bt, sl, qs, out, scale, window=window, causal=causal)
    ref = reference(q, kf, vf, bt, seq_lens, qsl, scale, window, causal)
    err = (out.float() - ref).abs().max().item()
    rel = err / max(ref.abs().max().item(), 1e-6)
    return err, rel, bool(torch.isfinite(out).all())


def correctness(dev):
    rng = random.Random(0)
    torch.manual_seed(0)
    cases = [
        # seq_lens, q_lens, nkv, G, D, block_size, window, causal, int8
        ([8], [8], 4, 4, 128, 16, 2048, False, False),
        ([100], [8], 4, 4, 128, 16, 2048, False, False),
        ([2056], [8], 4, 4, 128, 16, 2048, False, False),
        ([5000], [8], 4, 4, 128, 1616, 2048, False, False),
        ([107000], [8], 4, 4, 128, 1616, 2048, False, False),
        ([107000], [8], 4, 4, 128, 1616, 2048, True, False),
        ([3001], [5], 4, 4, 128, 16, 0, False, False),
        ([3001], [5], 4, 4, 128, 16, 0, True, False),
        ([3000, 70000, 9, 40000], [8, 8, 8, 8], 4, 4, 128, 1616, 2048, False, False),
        ([1234, 99], [1, 5], 2, 8, 128, 16, 64, True, False),
        ([4097, 333], [8, 3], 1, 6, 256, 16, 1000, False, False),
        ([77], [7], 2, 6, 256, 16, 0, True, False),
        ([8], [8], 4, 4, 128, 16, 2048, False, True),
        ([2056], [8], 4, 4, 128, 1616, 2048, False, True),
        ([107000], [8], 4, 4, 128, 1616, 2048, False, True),
        ([107000], [8], 4, 4, 128, 1616, 2048, True, True),
        ([3001], [5], 4, 4, 128, 16, 0, True, True),
        ([3000, 70000, 9, 40000], [8, 8, 8, 8], 4, 4, 128, 1616, 2048, False, True),
        ([1234, 99], [1, 5], 2, 8, 128, 16, 64, False, True),
        ([46008], [8], 2, 16, 128, 64, 0, True, False),
        ([46008, 300, 30017, 4096], [8, 1, 5, 8], 2, 16, 128, 64, 2048, True, False),
        ([3001, 99], [5, 8], 2, 16, 128, 16, 0, True, True),
    ]
    worst = 0.0
    for c in cases:
        err, rel, finite = case(*c, dev, rng)
        worst = max(worst, rel)
        ok = finite and rel < 5e-3
        print(f"{'PASS' if ok else 'FAIL'} {c}: max abs {err:.2e} rel {rel:.2e}", flush=True)
        if not ok:
            raise SystemExit(1)
    print(f"all correct, worst rel {worst:.2e}")


def bench(dev):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    def timeit(fn, iters=50):
        fn(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        ts = []
        for _ in range(iters):
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return sorted(ts)[iters // 2]

    from vllm.v1.kv_cache_interface import KVQuantMode

    bs, nkv, G, D, W = 1616, 4, 4, 128, 2048
    for L, int8 in ((4096, False), (107000, False), (4096, True), (107000, True)):
        nb = (L + bs - 1) // bs
        kc, vc, _, _ = make_cache(nb, bs, nkv, D, dev, int8)
        extra = {}
        if int8:
            # Triton reads the scales from separate views of the same rows.
            sc_k = kc[..., D:D + 4].contiguous().view(torch.float32)[..., 0]
            sc_v = vc[..., D:D + 4].contiguous().view(torch.float32)[..., 0]
            extra = dict(kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
                         k_scale_cache=sc_k, v_scale_cache=sc_v)
        bt = torch.arange(nb, dtype=torch.int32, device=dev)[None]
        sl = torch.tensor([L], dtype=torch.int32, device=dev)
        q = torch.randn(8, nkv * G, D, device=dev).half()
        out = torch.empty_like(q)
        qs = torch.tensor([0, 8], dtype=torch.int32, device=dev)
        ours = timeit(lambda: fp16_decode(q, kc, vc, bt, sl, qs, out, D ** -0.5,
                                          window=W, causal=False))
        tri = timeit(lambda: unified_attention(
            q=q, k=kc, v=vc, out=out, cu_seqlens_q=qs, max_seqlen_q=8, seqused_k=sl,
            max_seqlen_k=L, softmax_scale=D ** -0.5, causal=False,
            window_size=(W - 1, W - 1), block_table=bt, softcap=0.0, q_descale=None,
            k_descale=None, v_descale=None, **extra))
        print(f"ctx {L:>6} {'int8' if int8 else 'fp16'} W{W} non-causal q8: ours {ours:.3f} ms triton {tri:.3f} ms "
              f"({tri / ours:.1f}x)", flush=True)
        del kc, vc
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)
    dev = torch.device("cuda", args.gpu)
    correctness(dev)
    if args.bench:
        bench(dev)

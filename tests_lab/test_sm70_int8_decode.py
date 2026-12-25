#!/usr/bin/env python3
"""SM70 INT8 decode/verify kernel: correctness vs an fp32 reference on the
dequantized cache, plus timing vs vLLM's Triton unified_attention.

The cache is built in vLLM's packed int8_per_token_head layout
(``[K(256) | k_scale(4B) | V(256) | v_scale(4B)]`` per (block, slot, head)),
viewed the way TritonAttentionImpl._pth_key_value_caches views it.

usage: PYTHONPATH=<tree> python tests_lab/test_sm70_int8_decode.py [--bench] [--gpu N]
"""
import argparse
import random

import torch

from vllm.v1.attention.ops.sm70_int8_decode import int8_decode

import os
D, G = 256, 6
MAXP = int(os.environ['MAXP']) if os.environ.get('MAXP') else None


def make_cache(num_blocks, block_size, nkv, hnd: bool, dev):
    pad = 4
    if hnd:
        raw = torch.zeros(num_blocks, nkv, block_size, 2 * (D + pad), dtype=torch.int8,
                          device=dev)
        logical = raw
    else:
        raw = torch.zeros(num_blocks, block_size, nkv, 2 * (D + pad), dtype=torch.int8,
                          device=dev)
        logical = raw.transpose(1, 2)
    codes_k = torch.randint(-127, 128, (num_blocks, nkv, block_size, D), dtype=torch.int8,
                            device=dev)
    codes_v = torch.randint(-127, 128, (num_blocks, nkv, block_size, D), dtype=torch.int8,
                            device=dev)
    ks = torch.rand(num_blocks, nkv, block_size, device=dev) * 0.03 + 0.001
    vs = torch.rand(num_blocks, nkv, block_size, device=dev) * 0.03 + 0.001
    logical[..., :D] = codes_k
    logical[..., D:D + pad] = ks.unsqueeze(-1).view(torch.int8).view(*ks.shape, 4)
    logical[..., D + pad:2 * D + pad] = codes_v
    logical[..., 2 * D + pad:] = vs.unsqueeze(-1).view(torch.int8).view(*vs.shape, 4)
    key_cache, value_cache = logical.transpose(1, 2).split(D + pad, dim=-1)
    kf = (codes_k.float() * ks.unsqueeze(-1)).half().float()  # kernel stores half
    vf = (codes_v.float() * vs.unsqueeze(-1)).half().float()
    return key_cache, value_cache, kf, vf, (ks, vs, codes_k, codes_v)


def reference(q, kf, vf, block_table, seq_lens, qsl, block_size, scale):
    out = torch.zeros_like(q, dtype=torch.float32)
    nkv = kf.shape[1]
    for b in range(len(seq_lens)):
        q0, q1, L = qsl[b], qsl[b + 1], seq_lens[b]
        if q1 == q0:
            continue
        nb = (L + block_size - 1) // block_size
        blocks = block_table[b, :nb].long()
        ql = q1 - q0
        pos = torch.arange(L, device=q.device)
        lim = (L - ql) + torch.arange(ql, device=q.device)
        mask = pos[None, :] > lim[:, None]
        for h in range(nkv):  # per kv head: keeps the reference small
            k = kf[blocks, h].reshape(-1, D)[:L]
            v = vf[blocks, h].reshape(-1, D)[:L]
            qq = q[q0:q1, h * G:(h + 1) * G].float().transpose(0, 1)  # [G, ql, D]
            s = (qq @ k.T * scale).masked_fill(mask[None], float("-inf"))
            out[q0:q1, h * G:(h + 1) * G] = (s.softmax(-1) @ v).transpose(0, 1)
            del k, v, s
    return out


def case(seq_lens, q_lens, nkv, block_size, hnd, dev, rng):
    B = len(seq_lens)
    max_blocks = max((L + block_size - 1) // block_size for L in seq_lens)
    num_blocks = sum((L + block_size - 1) // block_size for L in seq_lens) + 3
    kc, vc, kf, vf, _ = make_cache(num_blocks, block_size, nkv, hnd, dev)
    perm = list(range(num_blocks))
    rng.shuffle(perm)
    bt = torch.zeros(B, max_blocks, dtype=torch.int32)
    i = 0
    for b, L in enumerate(seq_lens):
        for j in range((L + block_size - 1) // block_size):
            bt[b, j] = perm[i]
            i += 1
    bt = bt.to(dev)
    qsl = [0]
    for ql in q_lens:
        qsl.append(qsl[-1] + ql)
    T = qsl[-1]
    q = (torch.randn(T, nkv * G, D, device=dev) * 0.5).half()
    out = torch.full_like(q, float("nan"))
    scale = D ** -0.5
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    qs = torch.tensor(qsl, dtype=torch.int32, device=dev)
    int8_decode(q, kc, vc, bt, sl, qs, out, scale)
    ref = reference(q, kf, vf, bt, seq_lens, qsl, block_size, scale)
    err = (out.float() - ref).abs().max().item()
    rel = err / max(ref.abs().max().item(), 1e-6)
    return err, rel, bool(torch.isfinite(out).all())


def correctness(dev):
    rng = random.Random(0)
    torch.manual_seed(0)
    cases = [
        ([1], [1], 2, 1616, False), ([7], [7], 2, 1616, False), ([8], [8], 2, 1616, True),
        ([63], [1], 2, 16, False), ([64], [8], 2, 16, True), ([65], [3], 2, 16, False),
        ([5000], [8], 2, 1616, False), ([33000], [1], 2, 1616, True),
        ([131072], [8], 2, 1616, False), ([200003], [8], 2, 1616, False),
        ([3000, 70000, 9, 40000], [8, 8, 8, 8], 2, 1616, False),
        ([1234, 99999], [1, 5], 4, 1616, True), ([17, 2049, 777], [2, 8, 1], 1, 16, False),
    ]
    worst = 0.0
    for seq_lens, q_lens, nkv, bs, hnd in cases:
        err, rel, finite = case(seq_lens, q_lens, nkv, bs, hnd, dev, rng)
        worst = max(worst, rel)
        ok = finite and rel < 5e-3
        print(f"{'PASS' if ok else 'FAIL'} seq={seq_lens} q={q_lens} nkv={nkv} bs={bs} "
              f"{'HND' if hnd else 'NHD'}: max abs {err:.2e} rel {rel:.2e}", flush=True)
        if not ok:
            raise SystemExit(1)
    print(f"all correct, worst rel {worst:.2e}")


def bench(dev):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    def timeit(fn, iters=20):
        fn(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        ts = []
        for _ in range(iters):
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return sorted(ts)[iters // 2]

    bs, nkv = 1616, 2
    for L in (8192, 32768, 65536, 131072, 262144):
        nb = (L + bs - 1) // bs
        kc, vc, _, _, (ks, vs, _, _) = make_cache(nb, bs, nkv, False, dev)
        ks_v = ks.transpose(1, 2).contiguous()
        vs_v = vs.transpose(1, 2).contiguous()
        bt = torch.arange(nb, dtype=torch.int32, device=dev)[None]
        sl = torch.tensor([L], dtype=torch.int32, device=dev)
        row = []
        for ql in (1, 8):
            q = torch.randn(ql, nkv * G, D, device=dev).half()
            out = torch.empty_like(q)
            qs = torch.tensor([0, ql], dtype=torch.int32, device=dev)
            ours = timeit(lambda: int8_decode(q, kc, vc, bt, sl, qs, out, D ** -0.5,
                                              max_parts=MAXP))
            segs = 16
            extra = dict(seq_threshold_3D=64, num_par_softmax_segments=segs,
                         softmax_segm_output=torch.empty(ql, nkv * G, segs, D, device=dev),
                         softmax_segm_max=torch.empty(ql, nkv * G, segs, device=dev),
                         softmax_segm_expsum=torch.empty(ql, nkv * G, segs, device=dev))
            tri = timeit(lambda: unified_attention(
                q=q, k=kc, v=vc, out=out, cu_seqlens_q=qs, max_seqlen_q=ql, seqused_k=sl,
                max_seqlen_k=L, softmax_scale=D ** -0.5, causal=True, window_size=(-1, -1),
                block_table=bt, softcap=0.0, q_descale=None, k_descale=None,
                v_descale=None, kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
                k_scale_cache=ks_v, v_scale_cache=vs_v, **extra))
            row.append(f"q{ql}: ours {ours:7.3f} ms triton {tri:7.3f} ms ({tri / ours:5.1f}x)")
        floor = 2 * L * nkv * (D + 4) / 900e9 * 1e3
        print(f"ctx {L:>6}: " + " | ".join(row) + f" | floor {floor:.3f} ms", flush=True)
        del kc, vc
        torch.cuda.empty_cache()


def mixed_rows(dev):
    """Mixed prefill batch: the <= 8-token rows go through int8_decode_rows
    (gather -> kernel -> scatter); prefill rows must stay untouched."""
    from vllm.v1.attention.backends.flash_attn_v100 import int8_decode_rows

    rng = random.Random(1)
    torch.manual_seed(1)
    block_size, nkv = 1616, 2
    seq_lens = [9000, 70000, 300, 40000, 5000, 120000, 777]
    q_lens = [300, 8, 300, 5, 1, 63, 17]  # all but 0 and 2 are short (<= 63)
    max_blocks = max((L + block_size - 1) // block_size for L in seq_lens)
    num_blocks = sum((L + block_size - 1) // block_size for L in seq_lens) + 3
    kc, vc, kf, vf, _ = make_cache(num_blocks, block_size, nkv, False, dev)
    perm = list(range(num_blocks))
    rng.shuffle(perm)
    bt = torch.zeros(len(seq_lens), max_blocks, dtype=torch.int32)
    i = 0
    for b, L in enumerate(seq_lens):
        for j in range((L + block_size - 1) // block_size):
            bt[b, j] = perm[i]
            i += 1
    bt = bt.to(dev)
    qsl = [0]
    for ql in q_lens:
        qsl.append(qsl[-1] + ql)
    q = (torch.randn(qsl[-1], nkv * G, D, device=dev) * 0.5).half()
    out = torch.full_like(q, 7.0)
    scale = D ** -0.5
    sl = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    short = [r for r, ql in enumerate(q_lens) if ql <= 63]
    int8_decode_rows(q, kc, vc, bt, sl, qsl, short, out, scale)
    for r in range(len(q_lens)):
        rows = slice(qsl[r], qsl[r + 1])
        if r in short:
            ref = reference(q[rows], kf, vf, bt[r : r + 1], [seq_lens[r]],
                            [0, q_lens[r]], block_size, scale)
            rel = (out[rows].float() - ref).abs().max().item() / ref.abs().max().item()
            ok = rel < 5e-3 and bool(torch.isfinite(out[rows]).all())
            print(f"{'PASS' if ok else 'FAIL'} mixed short row req {r} q={q_lens[r]} "
                  f"seq={seq_lens[r]}: rel {rel:.2e}")
        else:
            ok = bool((out[rows] == 7.0).all())
            print(f"{'PASS' if ok else 'FAIL'} mixed prefill row req {r} untouched")
        if not ok:
            raise SystemExit(1)
    print("mixed rows correct")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    torch.cuda.set_device(args.gpu)
    dev = torch.device("cuda", args.gpu)
    correctness(dev)
    mixed_rows(dev)
    if args.bench:
        bench(dev)

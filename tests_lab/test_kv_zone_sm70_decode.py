"""KV zones on the SM70 tensor-core decode kernel (2026-11-07).

K5 int4z_decode (INT4 pages + INT8 shadow pages) == torch attention over the
   mixed dequant, for decode (q=1) and spec verify (q=8, causal), two sequences
   long enough for several partitions, GQA 6, caches as strided views like the
   runner's. Same check with zones off (pure INT4) and against the Triton
   unified_attention_int4 path the kernel replaces.
Small shapes (< 100 MB); runs next to production.
Run: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python tests_lab/test_kv_zone_sm70_decode.py
"""

from __future__ import annotations

import sys

import torch

from vllm.utils.math_utils import largest_power_of_2_divisor
from vllm.v1.attention.ops.int4_per_token_head import (
    reshape_and_cache_int4,
    single_rht,
    unified_attention_int4,
)
from vllm.v1.attention.ops.kv_zone_shadow import ZoneShadow
from vllm.v1.attention.ops.sm70_int8_decode import int4z_decode

dev = "cuda"
torch.manual_seed(0)
BS, H, G, D = 16, 4, 6, 256
QH = H * G
LENS = [3000, 777]
SINK, RECENT = 64, 512
NSH = 160


def deq4(kc, ks):
    bits = ks.view(torch.int32)
    zp = (bits & 0xF).float()
    sc = (bits & -16).view(torch.float32)
    lo = (kc & 0xF).float() - zp[..., None]
    hi = ((kc >> 4) & 0xF).float() - zp[..., None]
    return torch.stack([lo, hi], dim=-1).flatten(-2) * sc[..., None]


def main() -> int:
    npgs = [-(-n // BS) for n in LENS]
    nb = sum(npgs) + 7
    raw = torch.zeros(nb, H, BS, D + 32, dtype=torch.uint8, device=dev)
    kc, vc = raw.transpose(1, 2).split((D + 32) // 2, dim=-1)
    ks = torch.ones(nb, BS, H, dtype=torch.float32, device=dev)
    vs = torch.ones_like(ks)
    shadow_of = torch.full((nb,), -1, dtype=torch.int32, device=dev)
    zs = ZoneShadow(shadow_of, NSH, BS, H, D + 32, SINK, RECENT, dev)  # padded like the runner
    perm = torch.randperm(nb, device=dev).to(torch.int32)
    tables, nxt, used = [], 0, 0
    width = max(npgs)
    bt = torch.zeros(len(LENS), width, dtype=torch.int32, device=dev)
    keys, vals = [], []
    for b, (n, npg) in enumerate(zip(LENS, npgs)):
        pages = perm[nxt: nxt + npg]
        nxt += npg
        bt[b, :npg] = pages
        tables.append(pages)
        # shadow the sink pages and the recent window's pages (plus one stray page
        # outside the window, which must still read INT4)
        win_pages = set(range(-(-SINK // BS))) | set(range((n - RECENT) // BS, npg)) | {npg // 2}
        for bi in sorted(win_pages):
            shadow_of[pages[bi]] = used
            used += 1
        k = torch.randn(n, H, D, dtype=torch.float16, device=dev) * 2
        v = torch.randn(n, H, D, dtype=torch.float16, device=dev)
        k[:, :, 7] += 6  # an outlier channel, as real K has
        slots = pages.long()[torch.arange(n, device=dev) // BS] * BS + torch.arange(n, device=dev) % BS
        reshape_and_cache_int4(k, v, kc, vc, slots, k_scale_cache=ks, v_scale_cache=vs, zones=zs)
        keys.append(k)
        vals.append(v)
    assert used <= NSH

    b_norm = largest_power_of_2_divisor(D)
    scale = D ** -0.5

    def mixed(b, zones_on):
        pages = tables[b].long()
        n = LENS[b]
        kd = deq4(kc[pages][..., : D // 2], ks[pages]).flatten(0, 1)[:n]
        vd = deq4(vc[pages][..., : D // 2], vs[pages]).flatten(0, 1)[:n]
        if zones_on:
            for t in range(n):
                if not (t < SINK or t >= n - RECENT):
                    continue
                sh = int(shadow_of[pages[t // BS]])
                if sh >= 0:
                    kd[t] = zs.shk[sh, t % BS, :, :D].float() * zs.shks[sh, t % BS][:, None]
                    vd[t] = zs.shv[sh, t % BS, :, :D].float() * zs.shvs[sh, t % BS][:, None]
        return kd, vd

    ok = True
    for qlen in (1, 8):
        qsl = torch.tensor([0, qlen, 2 * qlen], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor(LENS, dtype=torch.int32, device=dev)
        q = torch.randn(2 * qlen, QH, D, dtype=torch.float16, device=dev)
        for zones_on in (True, False):
            zones = zs if zones_on else None
            out = torch.empty_like(q)
            int4z_decode(q, kc, vc, ks, vs, zones, bt, seq_lens, qsl, out, scale)
            ref = torch.empty(q.shape, dtype=torch.float32, device=dev)
            for b in range(2):
                kd, vd = mixed(b, zones_on)
                n = LENS[b]
                qr = single_rht(q[b * qlen:(b + 1) * qlen].float()).to(q.dtype).float()
                kk = kd.repeat_interleave(G, dim=1)
                vv = vd.repeat_interleave(G, dim=1)
                s = torch.einsum("qhd,thd->hqt", qr, kk) * (scale / b_norm)
                pos = torch.arange(n, device=dev)
                lim = n - qlen + torch.arange(qlen, device=dev)
                s = s.masked_fill(pos[None, None, :] > lim[None, :, None], float("-inf"))
                o = torch.einsum("hqt,thd->qhd", s.softmax(-1), vv)
                ref[b * qlen:(b + 1) * qlen] = single_rht(o, inverse=True) / b_norm
            tri = torch.empty_like(q)
            unified_attention_int4(
                q, kc, vc, tri, cu_seqlens_q=qsl, max_seqlen_q=qlen, seqused_k=seq_lens,
                max_seqlen_k=max(LENS), softmax_scale=scale, window_size=(-1, -1),
                block_table=bt, softcap=0.0, sinks=None, alibi_slopes=None,
                use_alibi_sqrt=False, qq_bias=None, output_scale=None, mm_prefix_range=None,
                k_scale_cache=ks, v_scale_cache=vs, zones=zones)
            e_ref = (out.float() - ref).abs().max().item()
            e_tri = (out.float() - tri.float()).abs().max().item()
            e_tri_ref = (tri.float() - ref).abs().max().item()
            good = e_ref < 5e-3 and torch.isfinite(out).all().item()
            ok &= good
            print(f"K5 q={qlen} zones={'on ' if zones_on else 'off'}: sm70 vs ref {e_ref:.2e}, "
                  f"vs triton {e_tri:.2e} (triton vs ref {e_tri_ref:.2e}) {'ok' if good else 'FAIL'}")
    # zones must change something in the window, or the test proves nothing
    qsl = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    q = torch.randn(2, QH, D, dtype=torch.float16, device=dev)
    o_on, o_off = torch.empty_like(q), torch.empty_like(q)
    sl = torch.tensor(LENS, dtype=torch.int32, device=dev)
    int4z_decode(q, kc, vc, ks, vs, zs, bt, sl, qsl, o_on, scale)
    int4z_decode(q, kc, vc, ks, vs, None, bt, sl, qsl, o_off, scale)
    d = (o_on - o_off).abs().max().item()
    print(f"K5 zones on vs off differ by {d:.2e} (must be > 0)")
    ok &= d > 0
    print("KVZ_SM70", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
"""GPU check of the KV-zone kernels (INT4 pages + INT8 shadow pages).

  K1 write: shadowed pages get the rotated K/V as symmetric INT8 (vs torch ref);
     INT4 pages are bit-identical to a zones-off write.
  K2 bridge (prefill convert): INT8 exactly for window tokens on shadowed pages,
     bit-identical to the zones-off convert everywhere else.
  K3 decode attention with zones == torch attention over the mixed dequant;
     zones on with no shadowed page == zones off, bitwise.
Small shapes (< 50 MB); runs next to production.
Run: CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. python tests_lab/test_kv_zone_kernels.py
"""

from __future__ import annotations

import sys

import torch

from vllm.utils.math_utils import largest_power_of_2_divisor
from vllm.v1.attention.backends.flash_attn_v100_int4 import make_int4_bridge_convert
from vllm.v1.attention.ops.int4_per_token_head import (
    reshape_and_cache_int4,
    single_rht,
    unified_attention_int4,
)
from vllm.v1.attention.ops.kv_zone_shadow import ZoneShadow

dev = "cuda"
torch.manual_seed(0)
BS, H, QH, D = 16, 2, 4, 256
NB, NSH = 24, 8
L = 150
SINK, RECENT = 4, 40


def deq4(kc, ks):  # [blk, slot, head, D/2] uint8, [blk, slot, head] fp32 -> fp32 [.., D]
    bits = ks.view(torch.int32)
    zp = (bits & 0xF).float()
    sc = (bits & -16).view(torch.float32)
    lo = (kc & 0xF).float() - zp[..., None]
    hi = ((kc >> 4) & 0xF).float() - zp[..., None]
    return torch.stack([lo, hi], dim=-1).flatten(-2) * sc[..., None]


def driver_check() -> bool:
    """K4: ZoneDriver maps manager blocks to kernel blocks (r=2) and keeps the GPU
    shadow_of equal to the CPU pool through steps, removals and invalidations."""
    from vllm.v1.attention.ops.kv_zone_shadow import ZoneDriver

    class FakeImpl:
        def _pth_key_value_caches(self, kv):
            return kv, kv

    kv = torch.zeros(40, BS, H, D // 2, dtype=torch.uint8, device=dev)  # 40 kernel blocks
    impls = [FakeImpl(), FakeImpl()]
    drv = ZoneDriver(impls, [kv, kv], manager_block_size=2 * BS, max_num_seqs=2, device=dev,
                     sink=SINK, recent=RECENT)
    good = drv.r == 2 and all(hasattr(i, "_kv_zones") for i in impls)
    drv.on_blocks("a", [3, 7], True)  # kernel blocks 6,7,14,15
    drv.step([("a", 0, 3 * BS + 5)])
    drv.on_blocks("a", [9], False)  # kernel 18,19
    drv.step([("a", 3 * BS + 5, BS)])
    drv.invalidate([3])  # kernel 6,7
    drv.on_blocks("b", [11], True)
    drv.step([("b", 0, BS)])
    drv.drop("a")
    gpu = drv.shadow_of.cpu().numpy()
    good &= (gpu == drv.pool.shadow_of).all()
    good &= gpu[6] < 0 and gpu[7] < 0 and gpu[22] >= 0  # invalidated; b's first kernel block
    print(f"K4 driver: r {drv.r}, GPU shadow_of == pool {bool((gpu == drv.pool.shadow_of).all())}, "
          f"attached kernel blocks {sorted(int(i) for i in (gpu >= 0).nonzero()[0])} | {drv.desc}")
    return bool(good)


def main() -> int:
    key = torch.randn(L, H, D, dtype=torch.float16, device=dev)
    val = torch.randn(L, H, D, dtype=torch.float16, device=dev)
    pages = torch.randperm(NB, device=dev)[: -(-L // BS)].to(torch.int32)
    slots = (pages.long()[torch.arange(L, device=dev) // BS] * BS
             + torch.arange(L, device=dev) % BS)

    def caches():
        return (torch.zeros(NB, BS, H, D // 2, dtype=torch.uint8, device=dev),
                torch.zeros(NB, BS, H, D // 2, dtype=torch.uint8, device=dev),
                torch.ones(NB, BS, H, dtype=torch.float32, device=dev),
                torch.ones(NB, BS, H, dtype=torch.float32, device=dev))

    shadow_of = torch.full((NB,), -1, dtype=torch.int32, device=dev)
    zs = ZoneShadow(shadow_of, NSH, BS, H, D, SINK, RECENT, dev)
    npg = len(pages)
    shadowed = [0, npg - 4, npg - 3, npg - 2, npg - 1]  # sink page + last 4 pages
    for i, bi in enumerate(shadowed):
        shadow_of[pages[bi]] = i

    c_off, c_on = caches(), caches()
    reshape_and_cache_int4(key, val, c_off[0], c_off[1], slots,
                           k_scale_cache=c_off[2], v_scale_cache=c_off[3])
    reshape_and_cache_int4(key, val, c_on[0], c_on[1], slots,
                           k_scale_cache=c_on[2], v_scale_cache=c_on[3], zones=zs)
    ok = True
    same4 = all(torch.equal(a, b) for a, b in zip(c_off, c_on))
    print(f"K1 INT4 pages identical with zones on: {same4}")
    ok &= same4
    kr = single_rht(key.float()).to(key.dtype).float()  # what the kernel quantizes
    vr = single_rht(val.float()).to(val.dtype).float()
    err8 = 0.0
    for t in range(L):
        bi, sl = t // BS, t % BS
        sh = int(shadow_of[pages[bi]])
        if sh < 0:
            continue
        for x, q8, s8 in ((kr, zs.shk, zs.shks), (vr, zs.shv, zs.shvs)):
            ref_s = (x[t].abs().amax(-1) / 127.0).clamp_min(1e-6)
            got = q8[sh, sl].float() * s8[sh, sl][:, None]
            err8 = max(err8, ((got - x[t]).abs() / ref_s[:, None]).max().item())
    print(f"K1 INT8 shadow max |err| in scale units: {err8:.3f} (<= 0.5 + eps)")
    ok &= err8 <= 0.51

    seq_lens = torch.tensor([L], dtype=torch.int32, device=dev)
    bt = pages[None, :]
    nt = npg * BS
    ko0 = torch.zeros(nt, H, D, dtype=torch.float16, device=dev)
    vo0, ko1, vo1 = ko0.clone(), ko0.clone(), ko0.clone()
    make_int4_bridge_convert(c_on[2], c_on[3])(c_on[0], c_on[1], bt, seq_lens, ko0[None], vo0[None])
    make_int4_bridge_convert(c_on[2], c_on[3], zones=zs)(c_on[0], c_on[1], bt, seq_lens,
                                                          ko1[None], vo1[None])
    b = largest_power_of_2_divisor(D)
    win = torch.zeros(L, dtype=torch.bool)
    for t in range(L):
        win[t] = int(shadow_of[pages[t // BS]]) >= 0 and (t < SINK or t >= L - RECENT)
    out_same = torch.equal(ko0[:L][~win], ko1[:L][~win]) and torch.equal(vo0[:L][~win], vo1[:L][~win])
    exp8 = torch.zeros(L, H, D, device=dev)
    for t in torch.nonzero(win).flatten().tolist():
        bi, sl = t // BS, t % BS
        sh = int(shadow_of[pages[bi]])
        exp8[t] = zs.shk[sh, sl].float() * zs.shks[sh, sl][:, None] / b ** 0.5
    e = (ko1[:L][win].float() - exp8[win]).abs().max().item()
    print(f"K2 bridge: non-window bitwise {out_same}, window tokens {int(win.sum())} "
          f"INT8 max err {e:.2e}")
    ok &= out_same and e < 2e-3

    s0 = 3 * BS  # segmented prefill: one segment [s0, L) converted with its offset
    conv = make_int4_bridge_convert(c_on[2], c_on[3], zones=zs)
    kseg, vseg = torch.zeros_like(ko1), torch.zeros_like(vo1)
    conv(c_on[0], c_on[1], bt[:, s0 // BS:], torch.tensor([L - s0], dtype=torch.int32, device=dev),
         kseg[None], vseg[None], tok0=s0, full_len=L)
    seg_same = torch.equal(kseg[: L - s0], ko1[s0:L]) and torch.equal(vseg[: L - s0], vo1[s0:L])
    print(f"K2 segmented convert (offset {s0}) == full convert rows: {seg_same}")
    ok &= seg_same

    q = torch.randn(1, QH, D, dtype=torch.float16, device=dev)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=dev)

    def attn(zones):
        out = torch.empty_like(q)
        unified_attention_int4(
            q, c_on[0], c_on[1], out, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=seq_lens,
            max_seqlen_k=L, softmax_scale=D ** -0.5, window_size=(-1, -1), block_table=bt,
            softcap=0.0, sinks=None, alibi_slopes=None, use_alibi_sqrt=False, qq_bias=None,
            output_scale=None, mm_prefix_range=None, k_scale_cache=c_on[2],
            v_scale_cache=c_on[3], zones=zones)
        return out.float()

    o_off = attn(None)
    o_on = attn(zs)
    kd = deq4(c_on[0][pages.long()], c_on[2][pages.long()]).flatten(0, 1)[:L]
    vd = deq4(c_on[1][pages.long()], c_on[3][pages.long()]).flatten(0, 1)[:L]
    for t in torch.nonzero(win).flatten().tolist():
        bi, sl = t // BS, t % BS
        sh = int(shadow_of[pages[bi]])
        kd[t] = zs.shk[sh, sl].float() * zs.shks[sh, sl][:, None]
        vd[t] = zs.shv[sh, sl].float() * zs.shvs[sh, sl][:, None]
    qr = single_rht(q.float()).to(q.dtype).float()
    kk = kd.repeat_interleave(QH // H, dim=1)
    vv = vd.repeat_interleave(QH // H, dim=1)
    s = torch.einsum("qhd,thd->hqt", qr, kk) * (D ** -0.5 / b)
    ref = torch.einsum("hqt,thd->qhd", s.softmax(-1), vv)
    ref = single_rht(ref, inverse=True) / b
    e3 = (o_on - ref).abs().max().item()
    shadow_of.fill_(-1)
    o_none = attn(zs)
    same3 = torch.equal(o_none, o_off)
    print(f"K3 decode: zones vs mixed ref max err {e3:.2e}; zones-on/no-shadow == off: {same3}; "
          f"on vs off differ {(o_on - o_off).abs().max().item():.2e}")
    ok &= e3 < 5e-3 and same3
    ok &= driver_check()
    print("KVZ_KERNELS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

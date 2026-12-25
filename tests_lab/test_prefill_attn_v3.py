#!/usr/bin/env python3
"""tetnic prefill attention v3 == v2, bitwise (2026-11-09).

v3 (csrc/attention_sm70/prefill_attn_v3.cuh) is v2 with the tile phases unrolled and the shared-memory addressing
precomputed; it must give the SAME bits as v2 on every shape, plain and segmented, so it inherits v2's accuracy
evidence. Also checks a few FP32 reference rows. D=128 (GQA 16, Muse Glimmer) has no v2: it is checked against FP32
rows only, with flat and with peaked scores, plain and segmented, next to the paged kernel it replaces.

usage: PYTHONPATH=<tree> python tests_lab/test_prefill_attn_v3.py [--so PATH_TO__prefill_attn_sm70_C.so]
Prints PREFILL_ATTN_V3 PASS / FAIL.
"""
import argparse
import importlib.util

import torch

D, SCALE = 256, 0.0625


def load_ext(path):
    if not path:
        import vllm._prefill_attn_sm70_C as ext
        return ext
    spec = importlib.util.spec_from_file_location("vllm._prefill_attn_sm70_C", path)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    return ext


def ref_rows(q, k, v, rows, causal, scale=SCALE):
    D = q.shape[3]
    lq, lk, hq, hkv = q.shape[1], k.shape[1], q.shape[2], k.shape[2]
    out = torch.empty(len(rows), hq, D, dtype=torch.float32, device=q.device)
    for i, r in enumerate(rows):
        limit = lk - lq + r + 1 if causal else lk
        for h in range(hq):
            kh = h // (hq // hkv)
            s = (q[0, r, h].float() @ k[0, :limit, kh].float().T) * scale
            out[i, h] = torch.softmax(s, -1) @ v[0, :limit, kh].float()
    return out


def check_d128(ext, fails):
    """(Lq, Lk, Hq, Hkv, causal) at D=128; the last three are Glimmer's shapes, timed."""
    try:
        from flash_attn_v100 import flash_attn_prefill_paged
    except ImportError:
        flash_attn_prefill_paged = None
    shapes = [(1, 1, 32, 2, True), (5, 5, 32, 2, True), (63, 200, 32, 2, True), (130, 130, 8, 2, True),
              (257, 1000, 12, 4, True), (500, 4096, 32, 2, False), (3, 9000, 2, 2, False),
              (4096, 4096, 32, 2, True), (700, 46001, 32, 2, True), (4096, 46001, 32, 2, True)]
    gen = torch.Generator().manual_seed(1)
    for lq, lk, hq, hkv, causal in shapes:
        for scale in (SCALE, 0.5):
            q, k, v = (torch.randn(1, n, h, 128, device="cuda", dtype=torch.float16)
                       for n, h in ((lq, hq), (lk, hkv), (lk, hkv)))
            if scale == 0.5:  # peaked: every query has one key it wants, anywhere it may look
                want = (torch.rand(lq, generator=gen) * (lk - lq + 1)).long().cuda()
                q = k[0, want].repeat_interleave(hq // hkv, 1)[None].contiguous()
            out = torch.full_like(q, float("nan"))
            ext.prefill_attn_v3_fwd(q, k, v, out, scale, causal)
            rows = sorted({0, lq // 2, lq - 1} | set(torch.randint(lq, (12,), generator=gen).tolist()))
            ref = ref_rows(q, k, v, rows, causal, scale)
            err = (out[0, rows].float() - ref).abs().max().item()
            note, ok = "", err < 4e-3 and not out.isnan().any()
            st = [torch.empty(lq, hq, device="cuda"), torch.empty(lq, hq, device="cuda"),
                  torch.empty(lq, hq, 128, device="cuda")]
            if lk > 3072:  # the same context in three segments gives the same bits
                seg, cuts = torch.empty_like(q), [0, 1024, 3072, lk]
                for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                    ext.prefill_attn_v3_seg(q, k[:, a:b].contiguous(), v[:, a:b].contiguous(), seg, scale, causal, a,
                                            lk, *st, i == 0, i == 2)
                same = torch.equal(seg, out)
                ok, note = ok and same, f", segments equal {same}"
            if flash_attn_prefill_paged is not None and causal and lk > 4096 and scale == 0.5:
                pages = (lk + 63) // 64
                table = torch.randperm(pages, device="cuda", dtype=torch.int32)
                kc, vc = (torch.zeros(pages, 64, hkv, 128, device="cuda", dtype=torch.float16) for _ in "kv")
                for cache, x in ((kc, k), (vc, v)):
                    full = torch.zeros(pages * 64, hkv, 128, device="cuda", dtype=torch.float16)
                    full[:lk] = x[0]
                    cache[table.long()] = full.view(pages, 64, hkv, 128)
                lens = torch.tensor([lk], dtype=torch.int32, device="cuda")
                old = None
                ms = []
                for new in (False, True):
                    for rep in range(4):
                        if rep == 1:
                            torch.cuda.synchronize()
                            a, b = (torch.cuda.Event(enable_timing=True) for _ in "ab")
                            a.record()
                        if new:
                            kd = kc.index_select(0, table).flatten(0, 1)[None, :lk]
                            vd = vc.index_select(0, table).flatten(0, 1)[None, :lk]
                            ext.prefill_attn_v3_fwd(q, kd, vd, out, scale, True)
                        else:
                            old = flash_attn_prefill_paged(q, kc, vc, table[None], lens, softmax_scale=scale, causal=True)
                    b.record()
                    torch.cuda.synchronize()
                    ms.append(a.elapsed_time(b) / 3)
                old_err = (old[0, rows].float() - ref).abs().max().item()
                tera = 4 * hq * 128 * lq * (lk - lq / 2) / ms[1] / 1e9
                note += f"; paged kernel {ms[0]:.1f} ms (err {old_err:.1e}) -> {ms[1]:.1f} ms with gathering, {tera:.0f} TFLOPS"
            print(f"D=128 Lq={lq:5d} Lk={lk:6d} Hq={hq:2d} Hkv={hkv} causal={causal} scale={scale}: "
                  f"max err vs fp32 {err:.2e}{note} {'ok' if ok else 'FAIL'}")
            if not ok:
                fails.append(("d128", lq, lk, hq, hkv, causal, scale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default="")
    args = ap.parse_args()
    ext = load_ext(args.so)
    torch.manual_seed(0)
    fails = []
    # (Lq, Lk, Hq, Hkv, causal): partial row/key tiles, GQA 6 / 3 / 1, TP=1 and TP=2 head counts, long KV
    shapes = [(1, 1, 24, 4, True), (7, 7, 24, 4, True), (63, 200, 12, 2, True), (130, 130, 6, 2, True),
              (257, 1000, 24, 4, True), (500, 4096, 12, 2, False), (4096, 4096, 24, 4, True),
              (4096, 12345, 24, 4, True), (1648, 33000, 12, 2, True), (3, 9000, 4, 4, False)]
    for lq, lk, hq, hkv, causal in shapes:
        q = torch.randn(1, lq, hq, D, device="cuda", dtype=torch.float16)
        k = torch.randn(1, lk, hkv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(1, lk, hkv, D, device="cuda", dtype=torch.float16)
        o2, o3 = torch.empty_like(q), torch.empty_like(q)
        ext.prefill_attn_v2_fwd(q, k, v, o2, SCALE, causal)
        ext.prefill_attn_v3_fwd(q, k, v, o3, SCALE, causal)
        torch.cuda.synchronize()
        same = torch.equal(o2, o3)
        rows = sorted({0, lq // 2, lq - 1})
        err = (o3[0, rows].float() - ref_rows(q, k, v, rows, causal)).abs().max().item()
        ok = same and err < 2e-3
        print(f"plain Lq={lq:5d} Lk={lk:6d} Hq={hq:2d} Hkv={hkv} causal={causal}: bitwise {same}, "
              f"max err vs fp32 {err:.2e} {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(("plain", lq, lk, hq, hkv, causal))
    # segmented: the context in 3 segments on BKV (128) multiples, v3_seg chain == v2_seg chain, == plain v2
    for lq, lk, hq, hkv in [(1648, 9000, 24, 4), (300, 5000, 12, 2)]:
        q = torch.randn(1, lq, hq, D, device="cuda", dtype=torch.float16)
        k = torch.randn(1, lk, hkv, D, device="cuda", dtype=torch.float16)
        v = torch.randn(1, lk, hkv, D, device="cuda", dtype=torch.float16)
        cuts = [0, 1024, 3072, lk]
        outs = {}
        for name, seg in (("v2", ext.prefill_attn_v2_seg), ("v3", ext.prefill_attn_v3_seg)):
            o = torch.empty_like(q)
            st_m = torch.empty(lq, hq, device="cuda"); st_l = torch.empty_like(st_m)
            st_o = torch.empty(lq, hq, D, device="cuda")
            for i in range(3):
                a, b = cuts[i], cuts[i + 1]
                seg(q, k[:, a:b].contiguous(), v[:, a:b].contiguous(), o, SCALE, True, a, lk, st_m, st_l, st_o,
                    i == 0, i == 2)
            outs[name] = o
        plain = torch.empty_like(q)
        ext.prefill_attn_v2_fwd(q, k, v, plain, SCALE, True)
        torch.cuda.synchronize()
        same = torch.equal(outs["v2"], outs["v3"]) and torch.equal(outs["v3"], plain)
        print(f"segmented Lq={lq} Lk={lk} Hq={hq} Hkv={hkv}: v3 chain == v2 chain == plain: {same}")
        if not same:
            fails.append(("seg", lq, lk, hq, hkv))
    if 128 in getattr(ext, "v3_head_dims", ()):
        check_d128(ext, fails)
    print("PREFILL_ATTN_V3", "PASS" if not fails else f"FAIL {fails}")


if __name__ == "__main__":
    main()

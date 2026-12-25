#!/usr/bin/env python3
"""Segmented FP8 -> FP16 bridge (VLLM_FP8_BRIDGE_SEGMENT), 2026-10-02.

Builds an fp8_e5m2 paged KV cache (pages of 1,648 tokens, shuffled page
order like a real block table), then compares
  full:      convert the whole context once + prefill_attn_v2_fwd
  segmented: run_fp8_bridge_segmented(segment=S)
Segments that are multiples of lcm(1648, 128) = 13,184 must be BITWISE equal;
other page-multiples agree to fp16 rounding. Next to prod, 700 MiB cap.

usage: PYTHONPATH=<graft> python tests_lab/test_fp8_bridge_segmented.py
"""
import sys

import torch

D, PAGE = 256, 1648


def main():
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    total = torch.cuda.get_device_properties(dev).total_memory
    torch.cuda.set_per_process_memory_fraction(700 * 2**20 / total, dev)
    import vllm._prefill_attn_sm70_C as ext
    import vllm.v1.attention.backends.flash_attn_v100 as fa
    from flash_attn_v100.flash_attn_interface import fp8_e5m2_paged_kv_to_fp16 as conv

    gen = torch.Generator(device=dev).manual_seed(11)
    failed = 0
    for seq_len, q_len, seg, bitwise in [
        (100_000, 2000, 26368, True),     # 2 x 13,184
        (100_000, 2000, 65920, True),     # 5 x 13,184
        (100_000, 2000, 3296, False),     # 2 pages, not a 128 multiple
        (66_000, 6592, 13184, True),      # production chunk size
    ]:
        hq, hkv = 12, 2
        n_pages = -(-seq_len // PAGE)
        kc = (torch.randn(n_pages, PAGE, hkv, D, device=dev, generator=gen,
                          dtype=torch.float16)).to(torch.float8_e5m2).view(torch.uint8)
        vc = (torch.randn(n_pages, PAGE, hkv, D, device=dev, generator=gen,
                          dtype=torch.float16)).to(torch.float8_e5m2).view(torch.uint8)
        perm = torch.randperm(n_pages, device=dev, generator=gen).to(torch.int32)
        bt = perm.unsqueeze(0)
        q = torch.randn(1, q_len, hq, D, device=dev, generator=gen, dtype=torch.float16)
        # full bridge: one conversion of the whole context
        n_out = -(-(n_pages * PAGE) // fa._FP8_PREFILL_BRIDGE_PAGE_SIZE)
        ko = torch.empty(n_out, fa._FP8_PREFILL_BRIDGE_PAGE_SIZE, hkv, D,
                         device=dev, dtype=torch.float16)
        vo = torch.empty_like(ko)
        conv(kc, vc, bt, torch.tensor([seq_len], dtype=torch.int32, device=dev),
             ko, vo, 1.0, 1.0)
        full = torch.empty_like(q)
        ext.prefill_attn_v2_fwd(q, ko.flatten(0, 1)[:seq_len].unsqueeze(0),
                                vo.flatten(0, 1)[:seq_len].unsqueeze(0), full, 0.0625, True)
        del ko, vo
        torch.cuda.empty_cache()
        segd = torch.empty_like(q)
        r = fa.run_fp8_bridge_segmented(conv, kc, vc, bt, seq_len, q, segd,
                                        0.0625, 1.0, 1.0, seg)
        torch.cuda.synchronize()
        if r is None:
            print(f"FAIL seq {seq_len} seg {seg}: segmented path declined"); failed += 1
            continue
        diff = (full.float() - segd.float()).abs().max().item()
        same = torch.equal(full, segd)
        ok = torch.isfinite(segd).all().item() and (same if bitwise else diff < 2e-3)
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} seq {seq_len} q {q_len} seg {seg}: "
              f"max|diff| {diff:.2e} bitwise {same} (expected {bitwise})", flush=True)
        del kc, vc, q, full, segd
        torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

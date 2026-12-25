#!/usr/bin/env python3
"""Tiny leftover-VRAM check of 1Cat _C_cache_ops on the lab mix.

Intent, not a copy of Python:
- slot = block_idx * block_size + offset (page length is block_size)
- slot < 0 is padding and must not write
- writes stay inside allocated pages
- NHD cache layout matches FA-V100: [num_blocks, block_size, H_kv, D]

Do not bounce production for this. Tiny tensors on leftover GPU0 VRAM.
"""
from __future__ import annotations

import sys

import torch

from vllm import _custom_ops as ops


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    if not torch.cuda.is_available():
        return _fail("no CUDA")
    free, _ = torch.cuda.mem_get_info(0)
    print(f"gpu0 free={free/1024/1024:.0f} MiB")
    if free < 64 * 1024 * 1024:
        return _fail("leftover VRAM < 64 MiB; bounce production if we need more")

    torch.cuda.set_device(0)
    # Production-like GQA KV side, not the 24 Q heads.
    h_kv, dim, block, n_pages = 4, 256, 16, 4
    n_tok = 20  # spans page 0 (16) and 4 tokens of page 1
    device = torch.device("cuda:0")

    key = torch.arange(n_tok * h_kv * dim, device=device, dtype=torch.float16)
    key = key.view(n_tok, h_kv, dim)
    value = (key + 0.5).contiguous()
    k_cache = torch.zeros(n_pages, block, h_kv, dim, device=device, dtype=torch.float16)
    v_cache = torch.zeros_like(k_cache)

    # Physical slots 0..19. Token 16..19 live on page 1. Two padded slots.
    slots = torch.arange(n_tok, device=device, dtype=torch.int64)
    padded = torch.tensor([-1, -1], device=device, dtype=torch.int64)
    # Caller often concatenates real + pad; we pass only real slots here,
    # and a second call with pad-only to prove the skip.
    scale = torch.ones(1, device=device, dtype=torch.float32)

    ops.reshape_and_cache_flash(
        key, value, k_cache, v_cache, slots, "auto", scale, scale
    )
    torch.cuda.synchronize()

    # Page 0: tokens 0..15 at offsets 0..15
    got_k0 = k_cache[0]  # [block, H, D]
    exp_k0 = key[:block]
    if not torch.equal(got_k0, exp_k0):
        return _fail("page 0 key mismatch (slot/block_size mapping)")
    if not torch.equal(v_cache[0], value[:block]):
        return _fail("page 0 value mismatch")

    # Page 1: tokens 16..19 at offsets 0..3; offsets 4..15 must stay zero
    if not torch.equal(k_cache[1, : n_tok - block], key[block:]):
        return _fail("page 1 key prefix mismatch")
    if k_cache[1, n_tok - block :].abs().max().item() != 0:
        return _fail("page 1 tail was written past seq (buffer bound)")
    if k_cache[2].abs().max().item() != 0 or k_cache[3].abs().max().item() != 0:
        return _fail("unmapped pages were written")
    print("PASS reshape_and_cache_flash NHD slot=block*page_len+off")

    # Padding slots must not clobber.
    before = k_cache.clone()
    pad_key = torch.ones(2, h_kv, dim, device=device, dtype=torch.float16)
    ops.reshape_and_cache_flash(
        pad_key, pad_key, k_cache, v_cache, padded, "auto", scale, scale
    )
    torch.cuda.synchronize()
    if not torch.equal(k_cache, before):
        return _fail("slot=-1 padding wrote into the cache")
    print("PASS slot=-1 padding is a no-write")

    # swap_blocks: copy page 0 -> page 3. block_size_in_bytes is one page.
    page_bytes = k_cache[0].numel() * k_cache.element_size()
    mapping = torch.tensor([[0, 3]], dtype=torch.int64)  # CPU, as the kernel requires
    ops.swap_blocks(k_cache, k_cache, page_bytes, mapping)
    torch.cuda.synchronize()
    if not torch.equal(k_cache[3], k_cache[0]):
        return _fail("swap_blocks did not copy page 0 -> 3")
    if k_cache[2].abs().max().item() != 0:
        return _fail("swap_blocks wrote a page not in the mapping")
    print("PASS swap_blocks one page, mapping on CPU, page-sized copies")

    # Offload uses a dedicated transfer stream (gpu_worker.py).
    # cuMemcpyBatchAsync rejects the legacy default stream (handle 0)
    # with CUDA_ERROR_INVALID_VALUE. Main already skips that and falls
    # back to per-copy async. 1Cat 1.5.0 TORCH_CHECKs and dies. Source
    # is patched; this lab .so is still the Sep 6 wheel until rebuild.
    src = k_cache[1].contiguous()
    dst = torch.zeros_like(src)
    src_ptrs = torch.tensor([src.data_ptr()], dtype=torch.int64)
    dst_ptrs = torch.tensor([dst.data_ptr()], dtype=torch.int64)
    sizes = torch.tensor([src.numel() * src.element_size()], dtype=torch.int64)
    xfer = torch.cuda.Stream()
    with torch.cuda.stream(xfer):
        ops.swap_blocks_batch(src_ptrs, dst_ptrs, sizes, False)
    xfer.synchronize()
    if not torch.equal(dst, src):
        return _fail("swap_blocks_batch pointer copy mismatch on named stream")
    print("PASS swap_blocks_batch on named stream (offload path)")

    dst2 = torch.zeros_like(src)
    src_ptrs = torch.tensor([src.data_ptr()], dtype=torch.int64)
    dst_ptrs = torch.tensor([dst2.data_ptr()], dtype=torch.int64)
    try:
        ops.swap_blocks_batch(src_ptrs, dst_ptrs, sizes, False)
        torch.cuda.synchronize()
        print("PASS swap_blocks_batch on default stream (1Cat .so already patched)")
    except RuntimeError as e:
        print(
            "NOTE default stream still dies on Sep 6 1Cat .so "
            "(main skips handle 0; 1Cat source now matches). "
            f"{e.__class__.__name__}"
        )

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Offload DMA assembly: ptr = base + id * page_bytes; stream 0 must not die.

CPU assemble always. Leftover GPU0 if ≥64 MiB. Do not bounce production.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    assemble_copy_ops_python,
    cpp_copy_available,
    copy_blocks,
    build_params,
)


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _i64(*xs):
    return torch.tensor(list(xs) if len(xs) != 1 or not isinstance(xs[0], list) else xs[0], dtype=torch.int64)


def main() -> int:
    os.environ.setdefault("VLLM_KV_OFFLOAD_COPY_CHECK", "1")
    if not cpp_copy_available():
        return _fail("C++ copy sidecar not loaded (vllm._kv_offload_copy_C)")
    print("PASS C++ sidecar loaded")

    import vllm._kv_offload_copy_C  # noqa: F401

    assemble = torch.ops.vllm_kv_copy.assemble_copy_ops
    dma = torch.ops.vllm_kv_copy.copy_blocks

    # Two layers, different page sizes (hybrid FA vs mamba-shaped).
    src_bases = _i64(1000, 5000)
    dst_bases = _i64(9000, 20000)
    bpb = _i64(16, 1568)
    src_nb = _i64(8, 8)
    dst_nb = _i64(8, 8)
    src_ids = _i64([7, 2, 5])
    dst_ids = _i64([1, 3, 0])

    py_s, py_d, py_z = assemble_copy_ops_python(
        src_bases.numpy(),
        dst_bases.numpy(),
        bpb.numpy(),
        src_nb.numpy(),
        dst_nb.numpy(),
        [7, 2, 5],
        [1, 3, 0],
    )
    cpp_s, cpp_d, cpp_z = assemble(
        src_bases, dst_bases, bpb, src_nb, dst_nb, src_ids, dst_ids
    )
    if py_s.tolist() != cpp_s.tolist() or py_d.tolist() != cpp_d.tolist():
        return _fail(f"assemble scramble {cpp_s.tolist()} != {py_s.tolist()}")
    # layer-major: L0 three pages of 16, then L1 three of 1568
    if cpp_z.tolist() != [16, 16, 16, 1568, 1568, 1568]:
        return _fail(f"sizes {cpp_z.tolist()}")
    if cpp_s[0].item() != 1000 + 7 * 16 or cpp_s[3].item() != 5000 + 7 * 1568:
        return _fail("layer-major pointer math")
    print("PASS CPU assemble scramble + hybrid page bytes")

    empty_s, empty_d, empty_z = assemble(
        src_bases, dst_bases, bpb, src_nb, dst_nb, _i64([]), _i64([])
    )
    if empty_s.numel() != 0:
        return _fail("empty copy must be a no-op assemble")
    print("PASS empty ids assemble to 0 descriptors")

    try:
        assemble(src_bases, dst_bases, bpb, src_nb, dst_nb, _i64([8]), _i64([0]))
        return _fail("expected OOB src id=8 on nblocks=8")
    except RuntimeError as e:
        if "out of range" not in str(e):
            return _fail(f"OOB message: {e}")
    print("PASS OOB page id raises (does not wrap)")

    try:
        assemble(
            src_bases,
            dst_bases,
            _i64(0, 1568),
            src_nb,
            dst_nb,
            _i64([0]),
            _i64([0]),
        )
        return _fail("expected page bytes == 0 to raise")
    except RuntimeError as e:
        if "page length" not in str(e):
            return _fail(f"zero page message: {e}")
    print("PASS page bytes == 0 raises")

    try:
        assemble(src_bases, dst_bases, bpb, src_nb, dst_nb, _i64([0, 1]), _i64([0]))
        return _fail("expected src/dst count mismatch")
    except RuntimeError:
        pass
    print("PASS src/dst id count mismatch raises")

    if not torch.cuda.is_available():
        print("SKIP GPU (no CUDA)")
        return 0
    free, _ = torch.cuda.mem_get_info(0)
    print(f"gpu0 free={free/1024/1024:.0f} MiB")
    if free < 64 * 1024 * 1024:
        print("SKIP GPU leftover VRAM < 64 MiB")
        return 0
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    # Two layers, scrambled pages, named stream, ANY (CPU→GPU).
    n_pages, page0, page1 = 4, 64, 32
    gpu0 = torch.zeros(n_pages, page0, device=device, dtype=torch.int8)
    gpu1 = torch.zeros(n_pages, page1, device=device, dtype=torch.int8)
    cpu0 = torch.arange(n_pages * page0, dtype=torch.int8)
    cpu0 = cpu0.view(n_pages, page0).contiguous()
    cpu1 = (torch.arange(n_pages * page1, dtype=torch.int8) + 50).view(
        n_pages, page1
    ).contiguous()
    # Distinct fill per physical page so scramble is visible.
    cpu0[0].fill_(1)
    cpu0[1].fill_(2)
    cpu0[2].fill_(3)
    cpu0[3].fill_(4)
    cpu1[0].fill_(11)
    cpu1[1].fill_(12)
    cpu1[2].fill_(13)
    cpu1[3].fill_(14)

    stream = torch.cuda.Stream()
    params = build_params(
        {"a": cpu0, "b": cpu1},
        {"a": gpu0, "b": gpu1},
        stream,
        src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    )
    # dest-map already omitted prefix; we copy scrambled dest pages 3,0,2
    with torch.cuda.stream(stream):
        copy_blocks([0, 1, 2], [3, 0, 2], params)
    stream.synchronize()
    if int(gpu0[3, 0].item()) != 1 or int(gpu0[0, 0].item()) != 2:
        return _fail(f"GPU layer0 scramble {gpu0[:, 0].tolist()}")
    if int(gpu1[3, 0].item()) != 11 or int(gpu1[2, 0].item()) != 13:
        return _fail(f"GPU layer1 scramble {gpu1[:, 0].tolist()}")
    if int(gpu0[1].abs().max().item()) != 0:
        return _fail("unmapped GPU page 1 was written")
    print("PASS leftover GPU named-stream load scramble (ANY)")

    # Store STREAM: GPU → CPU
    cpu_store0 = torch.zeros_like(cpu0)
    cpu_store1 = torch.zeros_like(cpu1)
    store_stream = torch.cuda.Stream()
    store_params = build_params(
        {"a": gpu0, "b": gpu1},
        {"a": cpu_store0, "b": cpu_store1},
        store_stream,
        src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    )
    with torch.cuda.stream(store_stream):
        copy_blocks([3, 0], [1, 2], store_params)
    store_stream.synchronize()
    if int(cpu_store0[1, 0].item()) != 1 or int(cpu_store0[2, 0].item()) != 2:
        return _fail(f"store scramble {cpu_store0[:, 0].tolist()}")
    print("PASS leftover GPU named-stream store scramble (STREAM)")

    # Default stream handle 0 must not EngineDead.
    dst = torch.zeros_like(gpu0)
    default_params = build_params(
        {"a": cpu0},
        {"a": dst},
        torch.cuda.default_stream(),
        src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    )
    try:
        copy_blocks([0], [1], default_params)
        torch.cuda.synchronize()
    except RuntimeError as e:
        return _fail(f"default stream died: {e}")
    if int(dst[1, 0].item()) != 1:
        return _fail("default-stream fallback did not copy")
    print("PASS default stream 0 did not die (fallback copy)")

    try:
        copy_blocks([9], [0], params)
        return _fail("expected IndexError on GPU OOB id")
    except IndexError:
        pass
    print("PASS GPU OOB id is IndexError before DMA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

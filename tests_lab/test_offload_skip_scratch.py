#!/usr/bin/env python3
"""Non-prefix-cacheable groups take no part in SimpleCPUOffload STORE/LOAD.

Intent (vLLM #56810): scratch (QSA ring, kpool tail) has no hash.
Lazy watermark must not bill those groups. CPU only. Do not bounce production.
"""
from __future__ import annotations

import torch

from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def _fa() -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )


def _ring() -> CircularBufferSpec:
    return CircularBufferSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=64,
        head_size_v=0,
        dtype=torch.float16,
    )


def _config(groups: list[KVCacheGroupSpec]) -> KVCacheConfig:
    tensors = []
    for group in groups:
        spec = group.kv_cache_spec
        page = spec.page_size_bytes
        tensors.append(
            KVCacheTensor(
                size=page * 16,
                layers=list(group.layer_names),
                layer_stride=page * 16,
                block_stride=page,
            )
        )
    return KVCacheConfig(
        num_blocks=16, kv_cache_tensors=tensors, kv_cache_groups=groups
    )


def main() -> int:
    fa = KVCacheGroupSpec(["layer_0"], _fa())
    ring = KVCacheGroupSpec(["qsa_ring"], _ring())
    with_ring = _config([fa, ring])
    without = _config([fa])
    if with_ring.prefix_cacheable_group_ids != (0,):
        return _fail(f"prefix ids {with_ring.prefix_cacheable_group_ids} want (0,)")
    if ring.kv_cache_spec.prefix_cacheable:
        return _fail("QSA ring must not be prefix-cacheable")
    target_with = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        with_ring, 64
    )
    target_without = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        without, 64
    )
    if target_with != target_without:
        return _fail(f"lazy target with ring {target_with} != without {target_without}")
    print("PASS lazy watermark ignores non-prefix-cacheable groups")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

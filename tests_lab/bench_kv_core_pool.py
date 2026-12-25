#!/usr/bin/env python3
"""Microbench: C++ KV core BlockPoolCore vs vLLM's Python BlockPool.

Stage S1 exit criterion (progress-reports/2026-09-25-kv-core-cpp-design.md
§6/§7): core ops >= 10x faster; allocate+free < 5 µs vs ~77 µs today.
Python BlockPool is measured as prod runs it (with the packed id-pool mirror
when vllm._block_pool_C is built; VLLM_BLOCK_POOL_CPP=0 turns it off).

Per-op numbers are the median of REPEATS timed batches, in µs.
CPU only. Does not touch production.
"""

from __future__ import annotations

import os
import statistics
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from vllm._kv_core_C import BlockPoolCore  # noqa: E402

from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402

N_BLOCKS = 8192
REPEATS = 7
ITERS = 2000


def digest(i: int) -> bytes:
    return i.to_bytes(8, "little") * 4


def timed(fn, iters: int = ITERS) -> float:
    samples = []
    for _ in range(REPEATS):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter_ns() - t0) / iters / 1000)
    return statistics.median(samples)


def bench_alloc_free(k: int) -> tuple[float, float]:
    py = BlockPool(N_BLOCKS, enable_caching=True, hash_block_size=16)
    cc = BlockPoolCore(N_BLOCKS, True)

    def py_op():
        py.free_blocks(py.get_new_blocks(k))

    def cc_op():
        ids, _ = cc.get_new_blocks(k)
        cc.free_blocks(ids)

    return timed(py_op), timed(cc_op)


def bench_cache_lookup(k: int) -> tuple[float, float]:
    """Insert k keys on k held blocks, look each up, evict them (one step's
    worth of cache_full_blocks + hits + eviction for k pages)."""
    py = BlockPool(N_BLOCKS, enable_caching=True, hash_block_size=16)
    cc = BlockPoolCore(N_BLOCKS, True)
    py_blocks = py.get_new_blocks(k)
    cc_ids, _ = cc.get_new_blocks(k)
    keys = [make_block_hash_with_group_id(digest(i), 0) for i in range(k)]
    digests = [digest(i) for i in range(k)]

    def py_op():
        for key, blk in zip(keys, py_blocks):
            py._insert_block_hash(key, blk, num_tokens=16)
        for key in keys:
            py.cached_block_hash_to_block.get_one_block(key)
        for blk in py_blocks:
            py._remove_cached_block_hashes(blk)

    def cc_op():
        for d, b in zip(digests, cc_ids):
            cc.insert_key(d, 0, b, 16)
        for d in digests:
            cc.get_one(d, 0)
        for b in cc_ids:
            cc.remove_keys(b)

    iters = max(50, ITERS // k)
    return timed(py_op, iters), timed(cc_op, iters)


def main() -> int:
    mirror = os.environ.get("VLLM_BLOCK_POOL_CPP", "1") != "0"
    print(
        f"BlockPool id-pool mirror: {'on' if mirror else 'off'}; "
        f"{N_BLOCKS} blocks; median of {REPEATS}"
    )
    print(f"{'op':<28}{'python µs':>12}{'core µs':>12}{'speedup':>10}")
    worst = float("inf")
    for k in (1, 8, 16, 32):
        p, c = bench_alloc_free(k)
        worst = min(worst, p / c)
        print(f"{f'allocate+free {k} blocks':<28}{p:>12.2f}{c:>12.2f}{p / c:>9.1f}x")
    for k in (8, 32, 128):
        p, c = bench_cache_lookup(k)
        worst = min(worst, p / c)
        print(
            f"{f'insert+lookup+evict {k} keys':<28}{p:>12.2f}{c:>12.2f}{p / c:>9.1f}x"
        )
    print(f"worst speedup {worst:.1f}x (S1 target >= 10x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

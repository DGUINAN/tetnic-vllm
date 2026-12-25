#!/usr/bin/env python3
"""Abort STORE partial-tail must not IndexError on dummy GPU block ids.

CPU only. Do not bounce production.
"""
from __future__ import annotations

from types import SimpleNamespace

from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler


class _Pool:
    def __init__(self, n: int) -> None:
        self.blocks = [
            SimpleNamespace(is_null=False, block_hash=None, block_id=i)
            for i in range(n)
        ]
        self.cached_block_hashes_by_block: dict = {}


def _sched(n_gpu: int = 4) -> SimpleCPUOffloadScheduler:
    s = SimpleCPUOffloadScheduler.__new__(SimpleCPUOffloadScheduler)
    s._gpu_block_pool = _Pool(n_gpu)
    s.cpu_coordinator = SimpleNamespace(enable_partial_hash_hits=True)
    s.hash_block_size = 16
    s.fa_block_size = 32
    s.fa_gidx = 0
    s._in_flight_store_gpu_blocks = set()
    s.cpu_block_pool = SimpleNamespace(
        cached_block_hash_to_block=SimpleNamespace(get_one_block=lambda _h: None)
    )
    return s


def _fail(msg: str) -> int:
    print("FAIL", msg)
    return 1


def main() -> int:
    s = _sched()
    # boundary_tokens=48, not on FA edge, block_idx=1
    req = SimpleNamespace(
        num_prompt_tokens=48, num_computed_tokens=48, block_hashes=[]
    )
    out = s._find_fa_partial_tail_source(req, ([-1, 9999],))
    if out is not None:
        return _fail(f"dummy/oor should skip, got {out}")
    print("PASS dummy/oor partial tail skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

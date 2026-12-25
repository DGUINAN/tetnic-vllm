#!/usr/bin/env python3
"""Scheduler-level KV cost: KVCacheManager on Python BlockPool vs CoreBlockPool.

Simulates what the scheduler asks of the KV manager for SEQS requests with
PROMPT-token prompts sharing a PREFIX-token prefix: prefix lookup + prefill
allocation per request, then DECODE steps of 1 + SPEC tokens each (allocate
+ cache), then free. Reports µs per decode step (all requests) and ms for
the admission phase. Same process, same requests; only VLLM_KV_CORE differs
at manager construction. Design: progress-reports/2026-09-25-kv-core-cpp-design.md.

CPU only. Does not touch production.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.v1.core.test_prefix_caching import (  # noqa: E402
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import init_none_hash  # noqa: E402

BLOCK = 16
N_BLOCKS = 16384
SEQS = int(os.environ.get("SEQS", "8"))
PROMPT = int(os.environ.get("PROMPT", "5400"))
PREFIX = int(os.environ.get("PREFIX", "2000"))
DECODE = int(os.environ.get("DECODE", "256"))
SPEC = int(os.environ.get("SPEC", "3"))
REPEATS = 5


def run_once(core: bool) -> tuple[float, float]:
    os.environ["VLLM_KV_CORE"] = "1" if core else "0"
    manager = make_kv_cache_manager(
        make_kv_cache_config(BLOCK, N_BLOCKS),
        max_model_len=65536,
        enable_caching=True,
        hash_block_size=BLOCK,
    )
    shared = list(range(PREFIX))
    reqs = [
        make_request(
            f"r{i}",
            shared + [100000 + i * PROMPT + t for t in range(PROMPT - PREFIX)],
            BLOCK,
            sha256,
        )
        for i in range(SEQS)
    ]
    t0 = time.perf_counter_ns()
    for req in reqs:
        blocks, n_hit, _ = manager.get_computed_blocks(req)
        assert manager.allocate_slots(req, PROMPT - n_hit, n_hit, blocks) is not None
        req.num_computed_tokens = PROMPT
    admit_ms = (time.perf_counter_ns() - t0) / 1e6
    steps = []
    for step in range(DECODE):
        t0 = time.perf_counter_ns()
        for req in reqs:
            for k in range(1 + SPEC):
                req.append_output_token_ids(7 + (step * 5 + k) % 1000)
            assert manager.allocate_slots(req, 1 + SPEC) is not None
            req.num_computed_tokens += 1 + SPEC
        steps.append((time.perf_counter_ns() - t0) / 1000)
    for req in reqs:
        manager.free(req)
    return admit_ms, statistics.median(steps)


def main() -> int:
    init_none_hash(sha256)
    print(
        f"{SEQS} requests x {PROMPT} tokens ({PREFIX} shared), {DECODE} decode "
        f"steps of {1 + SPEC} tokens, block {BLOCK}; median of {REPEATS}"
    )
    res = {}
    for core in (False, True):
        runs = [run_once(core) for _ in range(REPEATS)]
        res[core] = (
            statistics.median(r[0] for r in runs),
            statistics.median(r[1] for r in runs),
        )
    (pa, ps), (ca, cs) = res[False], res[True]
    print(f"{'':<22}{'python':>10}{'core':>10}{'saved':>10}")
    print(f"{'admission (ms)':<22}{pa:>10.2f}{ca:>10.2f}{pa - ca:>10.2f}")
    print(f"{'decode step (µs)':<22}{ps:>10.1f}{cs:>10.1f}{ps - cs:>10.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

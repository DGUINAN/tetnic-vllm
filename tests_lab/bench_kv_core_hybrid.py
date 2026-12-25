#!/usr/bin/env python3
"""Scheduler-level KV cost on the prod-shaped hybrid config (S2 baseline).

Groups as prod runs them (Qwen3.8-27B + DFlash2, --gdn-recover-state):
full attention, 3 GDN groups (Mamba "align", no spec scratch, no prefill
checkpoint blocks) and the DFlash2 draft (sliding window 2048); every
group's page is 1648 tokens; prefix hashes every HASH tokens.

Drives KVCacheManager the way the scheduler does for SEQS requests with
PROMPT-token prompts sharing a PREFIX-token prefix: lookup + prefill
allocation per request, then DECODE steps of 1 + SPEC tokens (allocate with
SPEC lookahead, skipped-block removal), then free. Reports ms for admission
and µs per decode step, Python BlockPool vs CoreBlockPool. PROFILE=1 prints
a cProfile of the core-pool decode loop (where S2 must cut).

CPU only. Does not touch production.
Design: progress-reports/2026-09-25-kv-core-cpp-design.md (S2).
"""

from __future__ import annotations

import cProfile
import os
import pstats
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from tests.v1.core.test_prefix_caching import (  # noqa: E402
    make_kv_cache_manager,
    make_request,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import init_none_hash  # noqa: E402
from vllm.v1.request import RequestStatus  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)

PAGE = 1648
HASH = int(os.environ.get("HASH", "16"))
N_BLOCKS = int(os.environ.get("N_BLOCKS", "4096"))
SEQS = int(os.environ.get("SEQS", "8"))
PROMPT = int(os.environ.get("PROMPT", "5400"))
PREFIX = int(os.environ.get("PREFIX", "2000"))
DECODE = int(os.environ.get("DECODE", "256"))
SPEC = int(os.environ.get("SPEC", "7"))
REPEATS = int(os.environ.get("REPEATS", "5"))
# Prod launches with --prefix-cache-retention-interval 1648 (one GDN state per
# page); 0 is the vLLM default.
RETENTION = int(os.environ.get("RETENTION", "1648"))
# GDN groups (prod 3); 0 leaves FA + draft SWA, so FA page events are not
# masked by Mamba ones (S6 mutation tests).
GDN = int(os.environ.get("GDN", "3"))


def prod_config() -> KVCacheConfig:
    def fa():
        return FullAttentionSpec(
            block_size=PAGE, num_kv_heads=1, head_size=1, dtype=torch.float32
        )

    def gdn():
        return MambaSpec(
            block_size=PAGE,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
            num_speculative_blocks=0,
        )

    draft = SlidingWindowSpec(
        block_size=PAGE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=2048,
    )
    groups = [KVCacheGroupSpec(["fa"], fa())]
    groups += [KVCacheGroupSpec([f"gdn{i}"], gdn()) for i in range(GDN)]
    groups.append(KVCacheGroupSpec(["draft"], draft))
    return KVCacheConfig(
        num_blocks=N_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=RETENTION,
    )


def build(core: bool, quiet: bool = False):
    os.environ["VLLM_KV_CORE"] = "1" if core else "0"
    os.environ["VLLM_KV_CORE_QUIET"] = "1" if quiet else "0"
    return make_kv_cache_manager(
        prod_config(),
        max_model_len=262144,
        enable_caching=True,
        hash_block_size=HASH,
        use_eagle=False,
    )


def make_reqs():
    shared = list(range(PREFIX))
    return [
        make_request(
            f"r{i}",
            shared + [100000 + i * PROMPT + t for t in range(PROMPT - PREFIX)],
            HASH,
            sha256,
        )
        for i in range(SEQS)
    ]


def admit(manager, reqs) -> float:
    t0 = time.perf_counter_ns()
    for req in reqs:
        blocks, n_hit, _ = manager.get_computed_blocks(req)
        assert (
            manager.allocate_slots(
                req, PROMPT - n_hit, n_hit, blocks, num_lookahead_tokens=SPEC
            )
            is not None
        )
        req.num_computed_tokens = PROMPT
        req.status = RequestStatus.RUNNING
    return (time.perf_counter_ns() - t0) / 1e6


def decode(manager, reqs, steps: int) -> list[float]:
    out = []
    for step in range(steps):
        t0 = time.perf_counter_ns()
        for req in reqs:
            manager.remove_skipped_blocks(req.request_id, req.num_computed_tokens)
            for k in range(1 + SPEC):
                req.append_output_token_ids(7 + (step * 5 + k) % 1000)
            assert (
                manager.allocate_slots(req, 1 + SPEC, num_lookahead_tokens=SPEC)
                is not None
            )
            req.num_computed_tokens += 1 + SPEC
        out.append((time.perf_counter_ns() - t0) / 1000)
    return out


def run_once(core: bool, quiet: bool = False) -> tuple[float, float]:
    manager = build(core, quiet)
    reqs = make_reqs()
    admit_ms = admit(manager, reqs)
    step_us = statistics.median(decode(manager, reqs, DECODE))
    for req in reqs:
        manager.free(req)
    return admit_ms, step_us


def main() -> int:
    init_none_hash(sha256)
    print(
        f"prod-shaped hybrid (FA + 3 GDN align + draft SWA 2048, page {PAGE}, "
        f"hash {HASH}, retention {RETENTION}): {SEQS} x {PROMPT} tokens ({PREFIX} shared), {DECODE} "
        f"decode steps of 1+{SPEC}; median of {REPEATS}"
    )
    res = {}
    for arm in ((False, False), (True, False), (True, True)):
        runs = [run_once(*arm) for _ in range(REPEATS)]
        res[arm] = (
            statistics.median(r[0] for r in runs),
            statistics.median(r[1] for r in runs),
        )
    (pa, ps), (ca, cs), (qa, qs) = res.values()
    print(f"{'':<22}{'python':>10}{'core':>10}{'+quiet':>10}")
    print(f"{'admission (ms)':<22}{pa:>10.2f}{ca:>10.2f}{qa:>10.2f}")
    print(f"{'decode step (µs)':<22}{ps:>10.1f}{cs:>10.1f}{qs:>10.1f}")
    if os.environ.get("PROFILE") == "1":
        manager = build(True, os.environ.get("VLLM_KV_CORE_QUIET") == "1")
        reqs = make_reqs()
        admit(manager, reqs)
        prof = cProfile.Profile()
        prof.enable()
        decode(manager, reqs, DECODE)
        prof.disable()
        pstats.Stats(prof).sort_stats("tottime").print_stats(25)
    return 0


if __name__ == "__main__":
    sys.exit(main())

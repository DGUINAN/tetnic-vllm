#!/usr/bin/env python3
"""Scheduler CPU per decode step on the prod shape (real Scheduler, CPU).

KV groups as prod: full attention, 3 GDN groups (Mamba "align"), DFlash2
draft (sliding window 2048); page 1648, prefix hash 16, retention 1648.
SEQS requests with PROMPT-token prompts are admitted and prefilled, then
decode: each step schedules 1 + SPEC tokens per request, the simulated
worker samples 1 + ACCEPT tokens and the drafter proposes SPEC new ones.
Reports p50 µs per step of schedule(), update_from_output() and
update_draft_token_ids(), for VLLM_KV_CORE_QUIET off and on. PROFILE=1
prints a cProfile of the decode loop (quiet on). S6 baseline:
progress-reports/2026-10-17-s6-quiet-decode.md.

CPU only. Does not touch production.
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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_KV_CORE", "1")
os.environ.setdefault("VLLM_KV_CORE_TABLES", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from tests.v1.core.utils import create_requests, create_scheduler  # noqa: E402
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput  # noqa: E402
from vllm.v1.structured_output import StructuredOutputManager  # noqa: E402

PAGE = 1648
HASH = 16
SEQS = int(os.environ.get("SEQS", "16"))
PROMPT = int(os.environ.get("PROMPT", "5400"))
SPEC = int(os.environ.get("SPEC", "7"))
ACCEPT = int(os.environ.get("ACCEPT", "3"))
DECODE = int(os.environ.get("DECODE", "300"))
N_BLOCKS = int(os.environ.get("N_BLOCKS", "4096"))
MAX_LEN = 65536


def kv_config() -> KVCacheConfig:
    fa = FullAttentionSpec(
        block_size=PAGE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    gdn = MambaSpec(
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
    groups = [KVCacheGroupSpec(["fa"], fa)]
    groups += [KVCacheGroupSpec([f"gdn{i}"], gdn) for i in range(3)]
    groups.append(KVCacheGroupSpec(["draft"], draft))
    return KVCacheConfig(
        num_blocks=N_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=PAGE,
    )


def build(quiet: bool) -> Scheduler:
    os.environ["VLLM_KV_CORE_QUIET"] = "1" if quiet else "0"
    base = create_scheduler(
        max_num_seqs=SEQS,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        block_size=PAGE,
        max_model_len=2048,
        num_speculative_tokens=SPEC,
        speculative_method="ngram",
        skip_tokenizer_init=True,
    )
    vc = base.vllm_config
    vc.model_config.max_model_len = MAX_LEN
    vc.scheduler_config.max_model_len = MAX_LEN
    vc.cache_config.mamba_cache_mode = "align"
    return Scheduler(
        vllm_config=vc,
        kv_cache_config=kv_config(),
        structured_output_manager=StructuredOutputManager(vc),
        block_size=PAGE,
        hash_block_size=HASH,
        log_stats=True,
    )


def step(s: Scheduler, times: dict[str, list[float]] | None) -> None:
    t0 = time.perf_counter_ns()
    out = s.schedule()
    t1 = time.perf_counter_ns()
    ids = list(out.num_scheduled_tokens)
    sampled = []
    for rid in ids:
        r = s.requests[rid]
        if r.num_computed_tokens + out.num_scheduled_tokens[rid] < r.num_tokens:
            sampled.append([])  # prefill chunk
        else:
            drafts = len(out.scheduled_spec_decode_tokens.get(rid, ()))
            sampled.append([7] * (1 + min(ACCEPT, drafts)))
    mro = ModelRunnerOutput(
        req_ids=ids,
        req_id_to_index={r: k for k, r in enumerate(ids)},
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )
    t2 = time.perf_counter_ns()
    s.update_from_output(out, mro)
    t3 = time.perf_counter_ns()
    running = [r.request_id for r in s.running]
    s.update_draft_token_ids(DraftTokenIds(running, [[9] * SPEC for _ in running]))
    t4 = time.perf_counter_ns()
    if times is not None:
        times["schedule"].append((t1 - t0) / 1000)
        times["update"].append((t3 - t2) / 1000)
        times["drafts"].append((t4 - t3) / 1000)


def run(quiet: bool, profile: bool = False) -> dict[str, float]:
    s = build(quiet)
    for r in create_requests(
        SEQS,
        num_tokens=PROMPT,
        max_tokens=10**6,
        ignore_eos=True,
        block_size=HASH,
        req_ids=[f"r{i}" for i in range(SEQS)],
    ):
        s.add_request(r)
    while any(r.num_computed_tokens < r.num_prompt_tokens for r in s.requests.values()):
        step(s, None)
    for _ in range(3):
        step(s, None)
    assert len(s.running) == SEQS, f"only {len(s.running)} running"
    times: dict[str, list[float]] = {"schedule": [], "update": [], "drafts": []}
    prof = cProfile.Profile() if profile else None
    if prof:
        prof.enable()
    for _ in range(DECODE):
        step(s, times)
    if prof:
        prof.disable()
        pstats.Stats(prof).sort_stats("tottime").print_stats(30)
    quiet_n = s.kv_cache_manager._quiet.num_quiet if s.kv_cache_manager._quiet else 0
    res = {k: statistics.median(v) for k, v in times.items()}
    res["quiet_pct"] = 100 * quiet_n / max(1, SEQS * DECODE)
    return res


def main() -> int:
    print(
        f"real Scheduler, prod KV shape (FA + 3 GDN align + SWA 2048, page {PAGE}, "
        f"hash {HASH}): {SEQS} x {PROMPT}-token prompts, {DECODE} decode steps of "
        f"1+{SPEC} (accept {ACCEPT}); p50 µs per step"
    )
    off, on = run(False), run(True)
    print(f"{'':<14}{'quiet off':>11}{'quiet on':>11}")
    for k in ("schedule", "update", "drafts"):
        print(f"{k:<14}{off[k]:>11.1f}{on[k]:>11.1f}")
    tot_off = sum(off[k] for k in ("schedule", "update", "drafts"))
    tot_on = sum(on[k] for k in ("schedule", "update", "drafts"))
    print(f"{'total':<14}{tot_off:>11.1f}{tot_on:>11.1f}")
    print(f"quiet verdicts: {on['quiet_pct']:.1f}% of request-steps")
    if os.environ.get("PROFILE") == "1":
        run(True, profile=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

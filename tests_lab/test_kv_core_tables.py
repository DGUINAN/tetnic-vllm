#!/usr/bin/env python3
"""S2.1 parity: per-request tables in the C++ core vs the Python managers.

Two KVCacheManagers get the same scheduler-shaped op stream: the oracle
(Python BlockPool + Python single-type managers, VLLM_KV_CORE=0) and the core
(CoreBlockPool + core tables, VLLM_KV_CORE=1 VLLM_KV_CORE_TABLES=1). Requests
come in families sharing prefixes that end mid-page (fine-grained hits, CoW),
prefill in page-aligned chunks, decode with 1..1+SPEC accepted tokens and
SPEC lookahead, get preempted when a step does not fit, finish, and CoW copy
endpoints are released after each step like the scheduler does. After every
op: the op's result, every request's table and cached count in every group,
every block's ref, each pool's free order and key count must be equal.

Configs: prod shape (FA + 3 Mamba align + draft SWA on its own pool), with
and without spec scratch, eagle on/off, single pool, FA only, SWA only.

CPU only. Run: python tests_lab/test_kv_core_tables.py [SEEDS] [STEPS]
Design: progress-reports/2026-09-25-kv-core-cpp-design.md (S2.1).
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from tests.v1.core.test_prefix_caching import (  # noqa: E402
    make_kv_cache_manager,
    make_request,
)
from tests.v1.core.utils import (  # noqa: E402
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    sliding_window_layer,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import init_none_hash  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
)
from vllm.v1.request import RequestStatus  # noqa: E402

PAGE = 32
HASH = 8


def _attn_spec():
    return AttentionSpec(block_size=PAGE, num_kv_heads=1, head_size=1, dtype=torch.float32)


def fa():
    return full_layer(_attn_spec())


def gdn(spec_blocks: int):
    # mamba_cache_mode="align" (base) == manager params enable_prefix_caching=True
    return mamba_layer(
        MambaSpec(block_size=PAGE, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=spec_blocks,
    )


def swa(window: int = 40):
    return sliding_window_layer(_attn_spec(), window)


def config(name: str, spec_blocks: int, blocks: int, retention: int | None) -> KVCacheConfig:
    if name == "fa":
        groups = [new_kv_cache_group(["fa"], fa())]
    elif name == "swa":
        groups = [new_kv_cache_group(["swa"], swa())]
    elif name == "fa_gdn":
        # No SWA group: fine-grained (sub-page) hits are on, so partial-tail
        # CoW and the Mamba producer tail run.
        groups = [new_kv_cache_group(["fa"], fa())]
        groups += [new_kv_cache_group([f"gdn{i}"], gdn(spec_blocks)) for i in range(3)]
    else:
        groups = [new_kv_cache_group(["fa"], fa())]
        groups += [new_kv_cache_group([f"gdn{i}"], gdn(spec_blocks)) for i in range(3)]
        groups.append(new_kv_cache_group(["draft"], swa()))
    tensors = []
    backing_num_blocks = {}
    if name == "prod":
        # Page-class pools: FA + GDN share backing 0, the draft has its own.
        tensors = [
            KVCacheTensor(size=1, layers=["fa", "gdn0", "gdn1", "gdn2"],
                          layer_stride=1, block_stride=1, backing_id=0),
            KVCacheTensor(size=1, layers=["draft"], layer_stride=1, block_stride=1,
                          backing_id=1),
        ]
        backing_num_blocks = {0: blocks, 1: max(8, blocks // 4)}
    if name == "fa" and retention:
        retention = 0  # FA-only models only accept 0
    return KVCacheConfig(num_blocks=blocks, kv_cache_tensors=tensors, kv_cache_groups=groups,
                         backing_num_blocks=backing_num_blocks,
                         prefix_cache_retention_interval=retention)


def build(cfg: KVCacheConfig, core: bool, use_eagle: bool):
    os.environ["VLLM_KV_CORE"] = "1" if core else "0"
    os.environ["VLLM_KV_CORE_TABLES"] = "1" if core else "0"
    m = make_kv_cache_manager(
        cfg, max_model_len=8192, enable_caching=True,
        hash_block_size=HASH if len(cfg.kv_cache_groups) > 1 else PAGE,
        use_eagle=use_eagle,
    )
    assert (m.coordinator._core_tables is not None) == core
    return m


class Mismatch(AssertionError):
    pass


COVER = {"external": 0, "hits": 0, "partial_hits": 0, "cow_copies": 0, "preemptions": 0,
         "refusals": 0, "retired_reclaimed": 0, "prefill_preemptions": 0,
         "preempt_states": 0, "boundary_states": 0, "partial_tails": 0}


def ids_of(blocks) -> list[list[int]] | None:
    if blocks is None:
        return None
    return [list(g) for g in blocks.get_block_ids(allow_none=True)] if hasattr(
        blocks, "get_block_ids") else blocks


def pools(m):
    return list(dict.fromkeys(mgr.block_pool for mgr in m.coordinator.single_type_managers))


def free_order(pool) -> list[int]:
    return [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]


def compare_state(a, b, req_ids, where: str) -> None:
    for pa, pb in zip(pools(a), pools(b), strict=True):
        if pa.get_num_free_blocks() != pb.get_num_free_blocks():
            raise Mismatch(f"{where}: free {pa.get_num_free_blocks()} vs {pb.get_num_free_blocks()}")
        if free_order(pa) != free_order(pb):
            raise Mismatch(f"{where}: free order differs")
        refs_a = [blk.ref_cnt for blk in pa.blocks]
        refs_b = [blk.ref_cnt for blk in pb.blocks]
        if refs_a != refs_b:
            bad = [i for i, (x, y) in enumerate(zip(refs_a, refs_b)) if x != y][:5]
            raise Mismatch(f"{where}: refs differ at {bad}: {[refs_a[i] for i in bad]} vs {[refs_b[i] for i in bad]}")
        hashes_a = [blk.block_hash for blk in pa.blocks]
        hashes_b = [blk.block_hash for blk in pb.blocks]
        if hashes_a != hashes_b:
            raise Mismatch(f"{where}: block hashes differ")
        if len(pa.cached_block_hash_to_block) != len(pb.cached_block_hash_to_block):
            raise Mismatch(f"{where}: key counts differ")
    for g, (ma, mb) in enumerate(zip(a.coordinator.single_type_managers,
                                     b.coordinator.single_type_managers, strict=True)):
        if len(ma.req_to_blocks) != len(mb.req_to_blocks):
            raise Mismatch(f"{where}: group {g} present {len(ma.req_to_blocks)} vs {len(mb.req_to_blocks)}")
        for r in req_ids:
            ta = [x.block_id for x in ma.req_to_blocks.get(r, [])]
            tb = [x.block_id for x in mb.req_to_blocks.get(r, [])]
            if ta != tb or (r in ma.req_to_blocks) != (r in mb.req_to_blocks):
                raise Mismatch(f"{where}: {r} group {g} table {ta} vs {tb}")
            if ma.num_cached_block.get(r) != mb.num_cached_block.get(r):
                raise Mismatch(f"{where}: {r} group {g} cached {ma.num_cached_block.get(r)} vs {mb.num_cached_block.get(r)}")
            pa_ = ma._partial_hit_reqs.get(r)
            pb_ = mb._partial_hit_reqs.get(r)
            if (pa_ is None) != (pb_ is None) or (
                pa_ is not None and (pa_[0], pa_[1].block_id) != (pb_[0], pb_[1].block_id)
            ):
                raise Mismatch(f"{where}: {r} group {g} partial {pa_} vs {pb_}")


def run(seed: int, steps: int, name: str, spec_blocks: int, use_eagle: bool,
        blocks: int, retention: int | None) -> int:
    rng = random.Random(seed)
    cfg = config(name, spec_blocks, blocks, retention)
    a, b = build(cfg, False, use_eagle), build(cfg, True, use_eagle)
    spec = 3
    families = [[rng.randrange(1, 50000) for _ in range(rng.randint(0, 200))] for _ in range(4)]
    waiting: list[str] = []
    running: list[str] = []
    reqs: dict[str, tuple] = {}
    target: dict[str, int] = {}
    n = 0
    ops = 0

    def both(fn, where):
        nonlocal ops
        ops += 1
        ra, rb = fn(a, 0), fn(b, 1)
        if ra != rb:
            raise Mismatch(f"{where}: result {ra} vs {rb}")
        return ra

    def alloc(m, i, r, *args, **kw):
        out = m.allocate_slots(reqs[r][i], *args, **kw)
        return None if out is None else [list(x) for x in out.get_block_ids()]

    def free(r, where="", finished=True):
        if finished:
            tails = both(lambda m, i: m.finalize_partial_tail_offloads(reqs[r][i]),
                         f"{where} partial tails {r}")
            COVER["partial_tails"] += len(tails)
        both(lambda m, i: m.free(reqs[r][i]), f"free {r}")

    def preempt(r, where):
        # S5d: the state the request resumes from is taken before its blocks
        # are freed (Scheduler._preempt_request).
        states = both(lambda m, i: m.preempt_state_offloads(reqs[r][i]),
                      f"{where} preempt state {r}")
        COVER["preempt_states"] += len(states)
        COVER["preemptions"] += 1
        free(r, where, finished=False)
        for q in reqs[r]:
            q.num_computed_tokens = 0
            q.status = RequestStatus.PREEMPTED

    for step in range(steps):
        where = f"seed {seed} {name} step {step}"
        if rng.random() < 0.35 or not (waiting or running):
            if reqs and rng.random() < 0.4:
                # Next chat turn: an earlier request's tokens + more.
                prev = reqs[rng.choice(list(reqs))][0]
                tokens = list(prev.all_token_ids)[: 7000] + [
                    rng.randrange(50000, 90000) for _ in range(rng.randint(1, 60))
                ]
            else:
                fam = rng.choice(families)
                tokens = fam[: rng.randint(0, len(fam))] + [
                    rng.randrange(50000, 90000) for _ in range(rng.randint(1, 160))
                ]
            r = f"r{n}"
            n += 1
            hb = HASH if len(cfg.kv_cache_groups) > 1 else PAGE
            reqs[r] = tuple(make_request(r, list(tokens), hb, sha256) for _ in range(2))
            waiting.append(r)
        if waiting and 0 < reqs[waiting[0]][0].num_computed_tokens < reqs[waiting[0]][0].num_tokens \
                and rng.random() < 0.15:
            # Preempted mid-prefill: the case S5d snapshots (a page-aligned
            # stop inside the prompt).
            COVER["prefill_preemptions"] += 1
            preempt(waiting[0], where)
        if waiting:
            r = waiting[0]
            ra, rb = reqs[r]
            start = ra.num_computed_tokens
            goal = ra.num_tokens
            hit_blocks = [None, None]
            hit = 0
            if start == 0:
                res = []
                for i, m in enumerate((a, b)):
                    blocks_, h, _ = m.get_computed_blocks(reqs[r][i])
                    hit_blocks[i] = blocks_
                    res.append((h, [list(x) for x in blocks_.get_block_ids()]))
                if res[0] != res[1]:
                    raise Mismatch(f"{where}: hit {res[0]} vs {res[1]}")
                hit = res[0][0]
                COVER["hits"] += hit > 0
                COVER["partial_hits"] += hit % PAGE != 0
            ext = 0
            if (
                start == 0
                and hit % PAGE == 0
                and rng.random() < 0.3
                and goal - hit > 2 * PAGE
            ):
                # A connector (host tier) continues the local hit from a page
                # boundary to the next place the host holds every group's
                # state: a page boundary (never the last token).
                ext = rng.randrange(0, goal - hit - 1) // PAGE * PAGE
                COVER["external"] += ext > 0
            begin = start + hit + ext
            if rng.random() < 0.5 or name in ("fa", "swa"):
                end = goal
            else:
                end = min(goal, (begin // PAGE + rng.randint(1, 3)) * PAGE)
            if end <= begin:
                end = goal
            num_new = end - begin
            look = spec if end == goal else 0
            if num_new > 0 or hit > 0 or ext > 0:
                out = both(
                    lambda m, i: alloc(
                        m, i, r, num_new, hit, hit_blocks[i], num_lookahead_tokens=look,
                        num_external_computed_tokens=ext,
                    ),
                    f"{where} prefill {r} [{begin},{end}) ext {ext}",
                )
                COVER["refusals"] += out is None
                if out is not None:
                    waiting.pop(0)
                    for q in reqs[r]:
                        q.num_computed_tokens = end
                        q.status = RequestStatus.RUNNING
                    if end >= goal:
                        running.append(r)
                    else:
                        waiting.insert(0, r)
            else:
                waiting.pop(0)
                running.append(r)
        for r in list(running):
            if rng.random() < 0.08:
                running.remove(r)
                free(r, where)
                continue
            k = rng.randint(1, 1 + spec)
            ra, rb = reqs[r]
            if ra.num_tokens + k + spec >= 8000:
                running.remove(r)
                free(r, where)
                continue
            tok = [rng.randrange(1, 90000) for _ in range(k)]
            for q in reqs[r]:
                q.append_output_token_ids(tok)
            out = both(lambda m, i: alloc(m, i, r, k, num_lookahead_tokens=spec),
                       f"{where} decode {r} +{k}")
            if out is None:
                running.remove(r)
                preempt(r, where)
                waiting.insert(0, r)
            else:
                for q in reqs[r]:
                    q.num_computed_tokens += k
        # get_num_common_prefix_blocks: upstream removed it as dead code (#64076, with
        # SchedulerOutput.num_common_prefix_blocks); nothing calls it, so it is no longer compared here.
        cps = []
        for m in (a, b):
            copies, retained = m.take_kv_cache_block_copies()
            cps.append([(c.src_block_id, c.dst_block_id) for c in copies])
            m.block_pool.free_blocks(retained)
        if cps[0] != cps[1]:
            raise Mismatch(f"{where}: copies {cps[0]} vs {cps[1]}")
        COVER["cow_copies"] += len(cps[0])
        bs = [m.take_boundary_state_offloads() for m in (a, b)]
        if bs[0] != bs[1]:
            raise Mismatch(f"{where}: boundary states {bs[0]} vs {bs[1]}")
        COVER["boundary_states"] += sum(len(v) for v in bs[0].values())
        nb = [m.take_new_block_ids_by_group() for m in (a, b)]
        if nb[0] != nb[1]:
            raise Mismatch(f"{where}: new ids {nb[0]} vs {nb[1]}")
        for m in (a, b):
            m.new_step_starts()
        compare_state(a, b, list(reqs), where)
    for r in running + waiting:
        free(r, f"seed {seed} {name} end")
    compare_state(a, b, list(reqs), f"seed {seed} {name} end")
    for p in pools(b):
        assert p.get_num_free_blocks() == p.num_gpu_blocks - 1, "leak"
    assert not b.coordinator._core_tables.handles, "handle leak"
    return ops


def run_resumable(seed: int, name: str, blocks: int, retention: int | None) -> int:
    """Resumable streaming parity (P2): one request pauses mid-stream
    (WAITING_FOR_STREAMING_REQ, resumable=True), holds its blocks while paused,
    resumes, and finishes. The C++ mirror must hold the paused request's table +
    blocks and keep them accounted, matching the Python oracle at every step.
    Focused: no preemption, no spec, no CoW — just pause -> held -> resume -> end."""
    rng = random.Random(seed)
    cfg = config(name, 0, blocks, retention)
    a, b = build(cfg, False, False), build(cfg, True, False)
    reqs: dict[str, tuple] = {}
    ops = 0

    def both(fn, where):
        nonlocal ops
        ops += 1
        ra, rb = fn(a, 0), fn(b, 1)
        if ra != rb:
            raise Mismatch(f"{where}: result {ra} vs {rb}")
        return ra

    def alloc(m, i, r, *args, **kw):
        out = m.allocate_slots(reqs[r][i], *args, **kw)
        return None if out is None else [list(x) for x in out.get_block_ids()]

    def free(r, where):
        both(lambda m, i: m.finalize_partial_tail_offloads(reqs[r][i]), f"{where} tails {r}")
        both(lambda m, i: m.free(reqs[r][i]), f"free {r}")

    r = "rs0"
    tokens = [rng.randrange(50000, 90000) for _ in range(rng.randint(64, 600))]
    reqs[r] = tuple(make_request(r, list(tokens), PAGE, sha256) for _ in range(2))
    for q in reqs[r]:
        q.resumable = True
    where = f"resumable seed {seed} {name}"

    # Prefill the whole prompt.
    hit_blocks: list = []
    res = []
    for i, m in enumerate((a, b)):
        bl, h, _ = m.get_computed_blocks(reqs[r][i])
        hit_blocks.append(bl)
        res.append((h, [list(x) for x in bl.get_block_ids()]))
    if res[0] != res[1]:
        raise Mismatch(f"{where}: hit {res[0]} vs {res[1]}")
    hit = res[0][0]
    goal = reqs[r][0].num_tokens
    out = both(lambda m, i: alloc(m, i, r, goal - hit, hit, hit_blocks[i],
                                  num_lookahead_tokens=0, num_external_computed_tokens=0),
               f"{where} prefill")
    if out is None:
        raise Mismatch(f"{where}: prefill refused")
    for q in reqs[r]:
        q.num_computed_tokens = goal
        q.status = RequestStatus.RUNNING

    MUT = os.environ.get("KV_MUT", "")
    # PAUSE: resumable streaming input pauses mid-stream; blocks must be held.
    for q in reqs[r]:
        q.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    if MUT == "a":  # regression: mirror frees the paused request's blocks
        b.free(reqs[r][1])
    elif MUT == "b":  # regression: paused request dropped from the active set
        b.coordinator._core_tables.pop_chain(r, b.coordinator.single_type_managers)
    # compare_state checks req_to_blocks + num_cached_block (held blocks) per group.
    compare_state(a, b, [r], f"{where} paused")

    # RESUME: append tokens and continue decoding from the held blocks.
    for q in reqs[r]:
        q.status = RequestStatus.RUNNING
    k = rng.randint(1, 8)
    tok = [rng.randrange(1, 90000) for _ in range(k)]
    for q in reqs[r]:
        q.append_output_token_ids(tok)
    if MUT == "c":  # regression: resume re-allocates from 0 instead of num_cached
        alloc(a, 0, r, k, num_lookahead_tokens=0)
        alloc(b, 1, r, goal, hit, hit_blocks[1], num_lookahead_tokens=0,
              num_external_computed_tokens=0)
    else:
        out = both(lambda m, i: alloc(m, i, r, k, num_lookahead_tokens=0), f"{where} resume +{k}")
        if out is None:
            raise Mismatch(f"{where}: resume refused")
    for q in reqs[r]:
        q.num_computed_tokens += k
    compare_state(a, b, [r], f"{where} resumed")

    # FINISH.
    free(r, where)
    compare_state(a, b, [r], f"{where} end")
    for p in pools(b):
        assert p.get_num_free_blocks() == p.num_gpu_blocks - 1, "leak"
    assert not b.coordinator._core_tables.handles, "handle leak"
    return ops


def run_resumable_multicycle(seed: int, name: str, blocks: int, retention: int | None) -> int:
    """Resumable streaming parity, MULTIPLE pause/resume cycles: a request
    pauses, resumes, pauses again, resumes again, then finishes. The mirror must
    hold blocks across every pause and append from num_cached on every resume.
    Focused: no preemption, no spec, no CoW."""
    rng = random.Random(seed)
    cfg = config(name, 0, blocks, retention)
    a, b = build(cfg, False, False), build(cfg, True, False)
    reqs: dict[str, tuple] = {}
    ops = 0

    def both(fn, where):
        nonlocal ops
        ops += 1
        ra, rb = fn(a, 0), fn(b, 1)
        if ra != rb:
            raise Mismatch(f"{where}: result {ra} vs {rb}")
        return ra

    def alloc(m, i, r, *args, **kw):
        out = m.allocate_slots(reqs[r][i], *args, **kw)
        return None if out is None else [list(x) for x in out.get_block_ids()]

    def free(r, where):
        both(lambda m, i: m.finalize_partial_tail_offloads(reqs[r][i]), f"{where} tails {r}")
        both(lambda m, i: m.free(reqs[r][i]), f"free {r}")

    r = "rsm"
    tokens = [rng.randrange(50000, 90000) for _ in range(rng.randint(64, 600))]
    reqs[r] = tuple(make_request(r, list(tokens), PAGE, sha256) for _ in range(2))
    for q in reqs[r]:
        q.resumable = True
    where = f"resumable-multi seed {seed} {name}"

    # Prefill the whole prompt.
    hit_blocks: list = []
    res = []
    for i, m in enumerate((a, b)):
        bl, h, _ = m.get_computed_blocks(reqs[r][i])
        hit_blocks.append(bl)
        res.append((h, [list(x) for x in bl.get_block_ids()]))
    if res[0] != res[1]:
        raise Mismatch(f"{where}: hit {res[0]} vs {res[1]}")
    hit = res[0][0]
    goal = reqs[r][0].num_tokens
    out = both(lambda m, i: alloc(m, i, r, goal - hit, hit, hit_blocks[i],
                                  num_lookahead_tokens=0, num_external_computed_tokens=0),
               f"{where} prefill")
    if out is None:
        raise Mismatch(f"{where}: prefill refused")
    for q in reqs[r]:
        q.num_computed_tokens = goal
        q.status = RequestStatus.RUNNING

    # TWO pause/resume cycles: hold blocks across every pause, append each resume.
    for cyc in (1, 2):
        for q in reqs[r]:
            q.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        compare_state(a, b, [r], f"{where} paused{cyc}")
        for q in reqs[r]:
            q.status = RequestStatus.RUNNING
        k = rng.randint(1, 8)
        tok = [rng.randrange(1, 90000) for _ in range(k)]
        for q in reqs[r]:
            q.append_output_token_ids(tok)
        out = both(lambda m, i: alloc(m, i, r, k, num_lookahead_tokens=0), f"{where} resume{cyc} +{k}")
        if out is None:
            raise Mismatch(f"{where}: resume{cyc} refused")
        for q in reqs[r]:
            q.num_computed_tokens += k
        compare_state(a, b, [r], f"{where} resumed{cyc}")

    # FINISH.
    free(r, where)
    compare_state(a, b, [r], f"{where} end")
    for p in pools(b):
        assert p.get_num_free_blocks() == p.num_gpu_blocks - 1, "leak"
    assert not b.coordinator._core_tables.handles, "handle leak"
    return ops


def drain_pair(a, b, req_ids, where: str) -> list[tuple[int, int]]:
    """Drain one scheduler step on both managers and compare its side effects."""
    cps = []
    for m in (a, b):
        copies, retained = m.take_kv_cache_block_copies()
        cps.append([(c.src_block_id, c.dst_block_id) for c in copies])
        m.block_pool.free_blocks(retained)
    if cps[0] != cps[1]:
        raise Mismatch(f"{where}: copies {cps[0]} vs {cps[1]}")
    COVER["cow_copies"] += len(cps[0])
    bs = [m.take_boundary_state_offloads() for m in (a, b)]
    if bs[0] != bs[1]:
        raise Mismatch(f"{where}: boundary states {bs[0]} vs {bs[1]}")
    COVER["boundary_states"] += sum(len(v) for v in bs[0].values())
    checkpoints = [m.take_mamba_prefill_checkpoints() for m in (a, b)]
    if checkpoints[0][0] != checkpoints[1][0]:
        raise Mismatch(f"{where}: checkpoints {checkpoints[0][0]} vs {checkpoints[1][0]}")
    for m, (_, retained) in zip((a, b), checkpoints, strict=True):
        m.block_pool.free_blocks(retained)
    nb = [m.take_new_block_ids_by_group() for m in (a, b)]
    if nb[0] != nb[1]:
        raise Mismatch(f"{where}: new ids {nb[0]} vs {nb[1]}")
    for m in (a, b):
        m.new_step_starts()
    compare_state(a, b, req_ids, where)
    return cps[0]


def run_partial_hit_cow(seed: int = 0, name: str = "fa_gdn",
                        retention: int | None = None, blocks: int = 200,
                        preempt_full: bool = False) -> int:
    """Deterministic sub-page hit, CoW copies, and producer-tail finalization.

    The first request caches a 24-token hash-ready tail of a 29-token prompt.
    A 49-token sibling then hits those 24 tokens, causing one CoW copy per
    group.  Finalizing the producer before free exercises the manager-level
    partial-tail API; it does not claim scheduler/connector reachability.
    With ``preempt_full``, a tight pool also forces decode refusal, preemption,
    and a resume lookup/allocation after the partial-hit/CoW sequence. The full
    hybrid resume is expected to refuse at the measured capacity boundary.
    """
    rng = random.Random(seed)
    cfg = config(name, 0, blocks, retention)
    a, b = build(cfg, False, False), build(cfg, True, False)
    reqs: dict[str, tuple] = {}
    ops = 0
    mut = os.environ.get("KV_MUT", "")
    where = f"deterministic partial-hit seed {seed} case=29+20"
    hash_size = HASH if len(cfg.kv_cache_groups) > 1 else PAGE

    def both(fn, label):
        nonlocal ops
        ops += 1
        ra, rb = fn(a, 0), fn(b, 1)
        if ra != rb:
            raise Mismatch(f"{where} {label}: result {ra} vs {rb}")
        return ra

    def alloc(m, i, r, *args, **kw):
        out = m.allocate_slots(reqs[r][i], *args, **kw)
        return None if out is None else [list(x) for x in out.get_block_ids()]

    r1 = "ph1"
    tokens = [rng.randrange(1, 50000) for _ in range(29)]
    reqs[r1] = tuple(make_request(r1, list(tokens), hash_size, sha256) for _ in range(2))
    hit_blocks = []
    res = []
    for i, m in enumerate((a, b)):
        blocks_, h, _ = m.get_computed_blocks(reqs[r1][i])
        hit_blocks.append(blocks_)
        res.append((h, [list(x) for x in blocks_.get_block_ids()]))
    if res[0] != res[1]:
        raise Mismatch(f"{where} producer lookup: hit {res[0]} vs {res[1]}")
    hit = res[0][0]
    first = (len(tokens) - 1) // hash_size * hash_size
    out = both(
        lambda m, i: alloc(m, i, r1, first - hit, hit, hit_blocks[i],
                           num_lookahead_tokens=0, num_external_computed_tokens=0),
        "producer allocate",
    )
    if out is None:
        raise Mismatch(f"{where} producer allocate: refused")
    for q in reqs[r1]:
        q.num_computed_tokens = first
        q.status = RequestStatus.RUNNING
    compare_state(a, b, [r1], f"{where} producer allocated")
    ops += 1
    drain_pair(a, b, [r1], f"{where} producer drained")

    tails = [m.finalize_partial_tail_offloads(reqs[r1][i]) for i, m in enumerate((a, b))]
    if tails[0] != tails[1]:
        raise Mismatch(f"{where} producer tails: {tails[0]} vs {tails[1]}")
    COVER["partial_tails"] += len(tails[0])
    if len(tails[0]) != 3:
        raise Mismatch(f"{where} producer tails: expected 3, got {tails[0]}")
    both(lambda m, i: m.free(reqs[r1][i]), "producer free")
    for m in (a, b):
        m.new_step_starts()
    compare_state(a, b, [r1], f"{where} producer freed")

    r2 = "ph2"
    tokens2 = tokens + [rng.randrange(50000, 90000) for _ in range(20)]
    reqs[r2] = tuple(make_request(r2, tokens2, hash_size, sha256) for _ in range(2))
    hit_blocks = []
    res = []
    for i, m in enumerate((a, b)):
        blocks_, h, _ = m.get_computed_blocks(reqs[r2][i])
        # Plant a core-side lost partial hit for the mutation harness.
        if mut == "partial_hit" and i == 1:
            h = 0
        hit_blocks.append(blocks_)
        res.append((h, [list(x) for x in blocks_.get_block_ids()]))
    if res[0] != res[1]:
        raise Mismatch(f"{where} sibling lookup: hit {res[0]} vs {res[1]}")
    hit = res[0][0]
    if hit != first or hit % PAGE == 0:
        raise Mismatch(f"{where} sibling lookup: expected partial hit {first}, got {hit}")
    COVER["hits"] += hit > 0
    COVER["partial_hits"] += 1
    out = both(
        lambda m, i: alloc(m, i, r2, len(tokens2) - hit, hit, hit_blocks[i],
                           num_lookahead_tokens=0, num_external_computed_tokens=0),
        "sibling allocate",
    )
    if out is None:
        raise Mismatch(f"{where} sibling allocate: refused")
    for q in reqs[r2]:
        q.num_computed_tokens = len(tokens2)
        q.status = RequestStatus.RUNNING
    compare_state(a, b, [r1, r2], f"{where} sibling allocated")
    if mut == "cow":
        # Plant a core-side lost CoW notification for the mutation harness.
        for mgr in b.coordinator.single_type_managers:
            mgr._pending_cow_copies.clear()
    ops += 1
    copies = drain_pair(a, b, [r1, r2], f"{where} sibling drained")
    if len(copies) != 4:
        raise Mismatch(f"{where} sibling drained: expected 4 CoW copies, got {copies}")

    if preempt_full:
        preempted = False
        for step in range(200):
            tok = [rng.randrange(1, 90000)]
            for q in reqs[r2]:
                q.append_output_token_ids(tok)
            out = both(
                lambda m, i: alloc(m, i, r2, 1, num_lookahead_tokens=0),
                f"{where} decode {step}",
            )
            if out is None:
                COVER["refusals"] += 1
                states = both(
                    lambda m, i: m.preempt_state_offloads(reqs[r2][i]),
                    f"{where} preempt state",
                )
                COVER["preempt_states"] += len(states)
                COVER["preemptions"] += 1
                if mut == "preempt_free":
                    # Plant a core-side leak: only the Python request is freed.
                    for i, m in enumerate((a, b)):
                        if i == 0:
                            m.free(reqs[r2][i])
                    ops += 1
                else:
                    both(lambda m, i: m.free(reqs[r2][i]), f"{where} preempt free")
                for q in reqs[r2]:
                    q.num_computed_tokens = 0
                    q.status = RequestStatus.PREEMPTED
                compare_state(a, b, [r1, r2], f"{where} preempted")
                preempted = True
                break
            for q in reqs[r2]:
                q.num_computed_tokens += 1
            step_copies = drain_pair(
                a, b, [r1, r2], f"{where} decode {step} drained"
            )
            COVER["cow_copies"] += len(step_copies)
        if not preempted:
            raise Mismatch(f"{where}: no full-pool refusal in 200 decode steps")

        # The scheduler resets a preempted request before looking up its hit again.
        for q in reqs[r2]:
            q.status = RequestStatus.RUNNING
            q.num_computed_tokens = 0
        hit_blocks = []
        res = []
        for i, m in enumerate((a, b)):
            blocks_, h, _ = m.get_computed_blocks(reqs[r2][i])
            hit_blocks.append(blocks_)
            res.append((h, [list(x) for x in blocks_.get_block_ids()]))
        if res[0] != res[1]:
            raise Mismatch(f"{where} resume lookup: {res[0]} vs {res[1]}")
        hit = res[0][0]
        COVER["hits"] += hit > 0
        COVER["partial_hits"] += hit % PAGE != 0
        goal = reqs[r2][0].num_tokens
        out = both(
            lambda m, i: alloc(
                m, i, r2, goal - hit, hit, hit_blocks[i],
                num_lookahead_tokens=0, num_external_computed_tokens=0,
            ),
            f"{where} resume allocate",
        )
        if out is None:
            # A full hybrid resume can be capacity-bound in this tight pool.
            # Both sides returned None; verify that exact boundary, then clean
            # up as a scheduler waiting case rather than claiming a resume pass.
            for m in (a, b):
                for p in pools(m):
                    assert m.last_refusal_needs[id(p)] == p.num_gpu_blocks
                    assert p.get_num_free_blocks() == p.num_gpu_blocks - 1
            COVER["refusals"] += 1
            for q in reqs[r2]:
                q.num_computed_tokens = 0
                q.status = RequestStatus.PREEMPTED
            both(lambda m, i: m.free(reqs[r2][i]), f"{where} resume refused free")
            compare_state(a, b, [r1, r2], f"{where} resume refused end")
            for p in pools(b):
                assert p.get_num_free_blocks() == p.num_gpu_blocks - 1, "leak"
            assert not b.coordinator._core_tables.handles, "handle leak"
            return ops
        for q in reqs[r2]:
            q.num_computed_tokens = goal
            q.status = RequestStatus.RUNNING
        compare_state(a, b, [r1, r2], f"{where} resumed")
        ops += 1
        resume_copies = drain_pair(
            a, b, [r1, r2], f"{where} resumed drained"
        )
        COVER["cow_copies"] += len(resume_copies)

    tails = [m.finalize_partial_tail_offloads(reqs[r2][i]) for i, m in enumerate((a, b))]
    if tails[0] != tails[1]:
        raise Mismatch(f"{where} sibling tails: {tails[0]} vs {tails[1]}")
    COVER["partial_tails"] += len(tails[0])
    both(lambda m, i: m.free(reqs[r2][i]), "sibling free")
    compare_state(a, b, [r1, r2], f"{where} end")
    for p in pools(b):
        assert p.get_num_free_blocks() == p.num_gpu_blocks - 1, "leak"
    assert not b.coordinator._core_tables.handles, "handle leak"
    return ops


def run_retired_reclaimed(seed: int = 0, name: str = "fa_gdn",
                          retention: int | None = None) -> int:
    """Chunked prefill retires hashed Mamba states; request free reclaims them."""
    rng = random.Random(seed)
    cfg = config(name, 0, 200, retention)
    a, b = build(cfg, False, False), build(cfg, True, False)
    reqs: dict[str, tuple] = {}
    ops = 0
    where = f"deterministic retired seed {seed} case=96x3"
    hash_size = HASH if len(cfg.kv_cache_groups) > 1 else PAGE
    r = "rr"
    tokens = [rng.randrange(1, 50000) for _ in range(96)]
    reqs[r] = tuple(make_request(r, list(tokens), hash_size, sha256) for _ in range(2))

    def both(fn, label):
        nonlocal ops
        ops += 1
        ra, rb = fn(a, 0), fn(b, 1)
        if ra != rb:
            raise Mismatch(f"{where} {label}: result {ra} vs {rb}")
        return ra

    def alloc(m, i, *args, **kw):
        out = m.allocate_slots(reqs[r][i], *args, **kw)
        return None if out is None else [list(x) for x in out.get_block_ids()]

    for end in (32, 64, 96):
        if end == 32:
            hit_blocks = []
            res = []
            for i, m in enumerate((a, b)):
                blocks_, h, _ = m.get_computed_blocks(reqs[r][i])
                hit_blocks.append(blocks_)
                res.append((h, [list(x) for x in blocks_.get_block_ids()]))
            if res[0] != res[1]:
                raise Mismatch(f"{where} initial lookup: hit {res[0]} vs {res[1]}")
            hit = res[0][0]
            out = both(lambda m, i: alloc(m, i, 32, hit, hit_blocks[i],
                                          num_lookahead_tokens=0,
                                          num_external_computed_tokens=0),
                       "chunk 32")
        else:
            out = both(lambda m, i: alloc(m, i, 32, num_lookahead_tokens=0),
                       f"chunk {end}")
        if out is None:
            raise Mismatch(f"{where} chunk {end}: refused")
        for q in reqs[r]:
            q.num_computed_tokens = end
            q.status = RequestStatus.RUNNING
        compare_state(a, b, [r], f"{where} allocated {end}")
        ops += 1
        drain_pair(a, b, [r], f"{where} drained {end}")

    # Python exposes the retired records directly.  C++ exposes the same
    # observable result through its free chain; require both chains to contain
    # every eligible retired block before counting a reclamation.
    retired = []
    for g, mgr in enumerate(a.coordinator.single_type_managers):
        table = mgr.req_to_blocks.get(r, [])
        for idx, block, block_hash in getattr(mgr, "_retired_states", {}).get(r, []):
            eligible = (
                block.ref_cnt == 0
                and block.block_hash == block_hash
                and idx < len(table)
                and table[idx].is_null
            )
            retired.append((g, idx, block.block_id, eligible))
    if not retired or not all(item[3] for item in retired):
        raise Mismatch(f"{where}: no eligible retired states: {retired}")

    chains = []
    for i, m in enumerate((a, b)):
        for mgr in m.coordinator.single_type_managers:
            mgr.cache_blocks_on_free(reqs[r][i])
        chain = m.coordinator.pop_blocks_for_free(reqs[r][i])
        chains.append(chain)
    chain_ids = [[block.block_id for block in chain] for chain in chains]
    if chain_ids[0] != chain_ids[1]:
        raise Mismatch(f"{where} free chain: {chain_ids[0]} vs {chain_ids[1]}")
    reclaimed = [block_id for _, _, block_id, _ in retired
                 if block_id in chain_ids[0]]
    if len(reclaimed) != len(retired):
        raise Mismatch(f"{where} free chain: retired {retired}, chain {chain_ids[0]}")
    COVER["retired_reclaimed"] += len(reclaimed)
    compare_state(a, b, [r], f"{where} popped")
    for m, chain in zip((a, b), chains, strict=True):
        m.block_pool.free_blocks(reversed(chain))
    for m in (a, b):
        m.new_step_starts()
    compare_state(a, b, [r], f"{where} end")
    for p in pools(b):
        assert p.get_num_free_blocks() == p.num_gpu_blocks - 1, "leak"
    assert not b.coordinator._core_tables.handles, "handle leak"
    return ops


def main() -> int:
    init_none_hash(sha256)
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    # retention: vLLM's default is 0 (prod); None = dense; 64 = 2 pages.
    # Positive intervals on the Mamba hybrids (prod, fa_gdn) are a
    # production feature of the tetnic line (live V100 runs 1648); restored
    # after the 1219 merge retired them behind upstream's None/0-only rule.
    cases = [
        ("prod", 0, True, 160, 0),
        ("prod", 0, True, 160, None),
        ("prod", 0, False, 160, 64),
        ("prod", 2, True, 200, 0),
        ("prod", 0, True, 60, 0),  # tight: preemption
        ("mixed", 0, True, 200, 0),
        ("fa_gdn", 0, True, 200, 0),
        ("fa_gdn", 0, False, 200, None),
        ("fa_gdn", 2, False, 240, 64),
        ("fa_gdn", 0, False, 70, 0),  # tight: preemption with partial hits
        ("fa", 0, False, 120, None),
        ("swa", 0, True, 60, 0),
        ("swa", 0, True, 60, None),
    ]
    total = 0
    # Deterministic coverage for paths that random families rarely reach.
    # Dense retention is required for the retired-state sequence; sparse
    # retention is covered by the partial-hit/CoW/tail case in both modes.
    for ret in (0, None):
        try:
            total += run_partial_hit_cow(0, "fa_gdn", ret)
        except Mismatch as e:
            print(f"FAIL deterministic partial-hit retention={ret}: {e}")
            return 1
    try:
        total += run_partial_hit_cow(0, "fa_gdn", 0, blocks=13, preempt_full=True)
    except Mismatch as e:
        print(f"FAIL deterministic partial-hit full-pool preemption: {e}")
        return 1
    try:
        total += run_retired_reclaimed(0, "fa_gdn", None)
    except Mismatch as e:
        print(f"FAIL deterministic retired retention=None: {e}")
        return 1
    print("PASS deterministic coverage: partial-hit/CoW/tails (2 retention modes), "
          "tight-pool preemption/refusal, retired (dense)")
    print("coverage limit: partial_tails is manager-level only; scheduler/connector production "
          "requires kv_transfer_config.is_kv_producer and is not exercised")
    print("coverage limit: retired deterministic case uses dense retention; the sparse 96x3 "
          "sequence produced no eligible retired states")
    case_filter = os.environ.get("GATE_CASES", "").split(",")
    for name, sb, eagle, blocks, ret in cases:
        if case_filter != [""] and not any(
            f in name for f in case_filter
        ):
            continue
        for seed in range(seeds):
            try:
                total += run(seed, steps, name, sb, eagle, blocks, ret)
            except Mismatch as e:
                print(f"FAIL {name} spec={sb} eagle={eagle} blocks={blocks} retention={ret}: {e}")
                return 1
        print(f"PASS {name} spec_blocks={sb} eagle={eagle} blocks={blocks} retention={ret}: {seeds} seeds x {steps} steps")
    # Resumable streaming parity (P2): pause holds blocks, resume continues, finish frees.
    for name, blocks, ret in [("prod", 160, 0), ("fa_gdn", 200, None)]:
        for seed in range(seeds):
            try:
                total += run_resumable(seed, name, blocks, ret)
            except Mismatch as e:
                print(f"FAIL resumable {name} blocks={blocks} retention={ret}: {e}")
                return 1
        print(f"PASS resumable {name} blocks={blocks} retention={ret}: {seeds} seeds")
    # Resumable streaming parity, MULTIPLE pause/resume cycles (hold across every pause).
    for name, blocks, ret in [("prod", 160, 0), ("fa_gdn", 200, None)]:
        for seed in range(seeds):
            try:
                total += run_resumable_multicycle(seed, name, blocks, ret)
            except Mismatch as e:
                print(f"FAIL resumable-multi {name} blocks={blocks} retention={ret}: {e}")
                return 1
        print(f"PASS resumable-multi {name} blocks={blocks} retention={ret}: {seeds} seeds")
    print(f"PASS all: {total} paired ops, tables == Python managers; coverage {COVER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tetnic S5 D2: page-class pools with every backing transferable
(VLLM_KV_HOST_DRAFT=1). The host tier keeps one pool per backing, transfers
carry global ids (base[backing] + pool id), and a host hit re-prefills
nothing."""

from dataclasses import replace as dc_replace

import pytest
import torch

from tests.v1.core.test_kv_cache_utils import new_kv_cache_spec, new_sliding_window_spec
from tests.v1.simple_kv_offload.test_scheduler import (
    make_request,
    make_scheduler_output,
    simulate_load_completion,
    simulate_store_completion,
)
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.tier_pools import (
    backing_bases,
    host_blocks_per_backing,
    transfer_backings,
)

PAGE = 16
FA, DRAFT = 0, 1


def _config(monkeypatch, draft: bool):
    if draft:
        monkeypatch.setenv("VLLM_KV_HOST_DRAFT", "1")
    else:
        monkeypatch.delenv("VLLM_KV_HOST_DRAFT", raising=False)
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=256))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.scheduler_config.max_num_seqs = 4
    fa = new_kv_cache_spec(block_size=PAGE, num_kv_heads=2, head_size=64)
    draft_spec = dc_replace(
        new_sliding_window_spec(
            block_size=PAGE, num_kv_heads=4, head_size=64, dtype=torch.float32, sliding_window=32
        ),
        non_causal_multi_token_decode=True,
    )
    groups = [
        # 12-09 merge: KVCacheGroupSpec removed upstream (see test_scheduler port).
        make_kv_cache_group(["fa.a", "fa.b"], fa),
        make_kv_cache_group(
            ["draft"],
            draft_spec,
            manager_cls=SlidingWindowManager,
            manager_config=SlidingWindowManager.config(sliding_window=32),
        ),
    ]
    cfg = kv_cache_planning.get_kv_cache_config_from_memory(
        vllm_config, groups, 200 * 2 * fa.page_size_bytes
    )
    return vllm_config, cfg


def _scheduler(vllm_config, cfg, capacity_blocks: int = 40):
    fa_bytes = next(t for t in cfg.kv_cache_tensors if "fa.a" in t.layers)
    per_block = fa_bytes.size // cfg.num_blocks_of(fa_bytes)
    sched = SimpleCPUOffloadScheduler(
        vllm_config=vllm_config,
        kv_cache_config=cfg,
        cpu_capacity_bytes=per_block * capacity_blocks,
        scheduler_block_size=PAGE,
        hash_block_size=PAGE,
    )
    gpu = get_kv_cache_coordinator(
        kv_cache_config=cfg,
        max_model_len=256,
        max_in_flight_tokens=vllm_config.max_in_flight_tokens,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=PAGE,
        hash_block_size=PAGE,
    )
    sched.bind_gpu_pools(gpu)
    return sched, gpu


def _alloc(pool, request, n, group_id):
    blocks = pool.get_new_blocks(n)
    pool.cache_full_blocks(
        request=request,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=min(n, len(request.block_hashes)),
        block_size=PAGE,
        kv_cache_group_id=group_id,
    )
    return blocks


def test_draft_knob_off_keeps_one_transfer_pool(monkeypatch):
    vllm_config, cfg = _config(monkeypatch, draft=False)
    assert len({t.backing_id for t in cfg.kv_cache_tensors}) == 2
    # One pool (the fattest class) transfers; the other is rebuilt.
    assert len(cfg.transfer_group_ids) == 1
    sched, _ = _scheduler(vllm_config, cfg)
    assert sched._rebuild_tail_tokens > 0
    assert sched.cpu_pools.single


def test_draft_knob_on_host_pool_per_backing(monkeypatch):
    vllm_config, cfg = _config(monkeypatch, draft=True)
    assert cfg.transfer_group_ids == (FA, DRAFT)
    backings = transfer_backings(cfg)
    assert len(backings) == 2
    sched, gpu = _scheduler(vllm_config, cfg)
    assert sched._rebuild_tail_tokens == 0
    assert sched.prefix_cacheable_group_ids == frozenset({FA, DRAFT})
    # Both groups vote in the host lookup (nothing restricted).
    looked_up = {
        g for grp in sched.cpu_coordinator.attention_groups for g in grp.group_ids
    }
    assert looked_up == {FA, DRAFT}
    # One host pool per backing, stacked like the worker's host tensors.
    assert not sched.cpu_pools.single
    assert sched.cpu_pools.base == backing_bases(sched.cpu_kv_cache_config, backings)
    assert sched.gpu_pools.base == backing_bases(cfg, backings)
    # Host bytes split as the GPU pools do: same fraction of each pool.
    per = host_blocks_per_backing(cfg, sched.cpu_kv_cache_config and 10**9, backings)
    gpu_n = {b: len(gpu._block_pools[b].blocks) for b in backings}
    ratios = {b: per[b] / gpu_n[b] for b in backings}
    assert max(ratios.values()) - min(ratios.values()) < 0.02
    assert sched.num_cpu_blocks == sum(
        len(sched.cpu_pools.pools[b].blocks) for b in backings
    )


def test_draft_round_trip_global_ids(monkeypatch):
    vllm_config, cfg = _config(monkeypatch, draft=True)
    sched, gpu = _scheduler(vllm_config, cfg)
    fa_pool = gpu._block_pools[gpu._group_backings[FA]]
    draft_pool = gpu._block_pools[gpu._group_backings[DRAFT]]
    draft_b = gpu._group_backings[DRAFT]
    lo = sched.gpu_pools.base[draft_b]
    cpu_lo = sched.cpu_pools.base[draft_b]
    cpu_hi = cpu_lo + len(sched.cpu_pools.pools[draft_b].blocks)

    n = 6
    req = make_request(num_blocks=n)
    fa_blocks = _alloc(fa_pool, req, n, FA)
    draft_blocks = _alloc(draft_pool, req, n, DRAFT)
    kv = KVCacheBlocks(blocks=(fa_blocks, draft_blocks))
    req.num_computed_tokens = n * PAGE
    sched.update_state_after_alloc(req, kv, num_external_tokens=0)
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: n * PAGE}, new_reqs={req.request_id: kv.get_block_ids()}
        )
    )
    pairs = list(zip(meta.store_gpu_blocks, meta.store_cpu_blocks))
    assert len(pairs) == 2 * n
    assert {g for g, _ in pairs if g < lo} == {b.block_id for b in fa_blocks}
    assert {g - lo for g, _ in pairs if g >= lo} == {b.block_id for b in draft_blocks}
    for g, c in pairs:  # a pair never crosses backings
        assert (g >= lo) == (cpu_lo <= c < cpu_hi)
    simulate_store_completion(sched, meta.store_event)

    req2 = Request(
        request_id="req-draft-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    # No draft tail left for re-prefill: the hit reaches the last full page.
    assert is_async and hit == n * PAGE

    fa2 = fa_pool.get_new_blocks(n)
    draft2 = draft_pool.get_new_blocks(n)
    kv2 = KVCacheBlocks(blocks=(fa2, draft2))
    sched.update_state_after_alloc(req2, kv2, num_external_tokens=hit)
    meta2 = sched.build_connector_meta(make_scheduler_output({req2.request_id: 1}))
    load = list(zip(meta2.load_gpu_blocks, meta2.load_cpu_blocks))
    assert {g for g, _ in load if g < lo} == {b.block_id for b in fa2}
    draft_loaded = {g - lo for g, _ in load if g >= lo}
    # SWA window 32 = 2 pages before the hit end are loaded; older are null.
    assert draft_loaded and draft_loaded <= {b.block_id for b in draft2}
    for g, c in load:
        assert (g >= lo) == (cpu_lo <= c < cpu_hi)
    simulate_load_completion(sched, {req2.request_id})

    # No pin leaks: every host block is back to ref 0; GPU blocks hold only
    # their allocation ref.
    for pool in sched.cpu_pools.pools.values():
        assert all(b.ref_cnt == 0 for b in pool.blocks)
    assert all(b.ref_cnt == 1 for b in fa2 + draft2)


def test_backing_split_copies_each_backing_with_local_ids(monkeypatch):
    from vllm.v1.simple_kv_offload import copy_backend

    calls = []
    monkeypatch.setattr(
        copy_backend, "copy_blocks", lambda s, d, p: calls.append((p, list(s), list(d)))
    )
    parts = [
        copy_backend.BackingCopySpec(0, 10, 0, {}, {}),
        copy_backend.BackingCopySpec(10, 5, 100, {}, {}),
    ]
    store = copy_backend._BackingSplit(parts, ["p0", "p1"], is_store=True)
    store.copy([3, 11, 4, 14], [7, 102, 8, 101])
    assert calls == [("p0", [3, 4], [7, 8]), ("p1", [1, 4], [2, 1])]
    calls.clear()
    load = copy_backend._BackingSplit(parts, ["l0", "l1"], is_store=False)
    load.copy([101, 5], [12, 2])  # src = cpu, dst = gpu
    assert calls == [("l0", [5], [2]), ("l1", [1], [2])]


@pytest.mark.parametrize("core", ["0", "1"])
def test_gpu_hit_refreshes_host_copies_in_their_own_pools(monkeypatch, core):
    """A prefix found on the GPU is refreshed on the host page by page in the
    pool that owns it; the pages of the second pool were released unheld."""
    monkeypatch.setenv("VLLM_KV_CORE", core)
    vllm_config, cfg = _config(monkeypatch, draft=True)
    sched, gpu = _scheduler(vllm_config, cfg)
    pools = [gpu._block_pools[gpu._group_backings[g]] for g in (FA, DRAFT)]
    n = 6
    req = make_request(num_blocks=n)
    kv = KVCacheBlocks(blocks=tuple(_alloc(p, req, n, g) for g, p in enumerate(pools)))
    req.num_computed_tokens = n * PAGE
    sched.update_state_after_alloc(req, kv, num_external_tokens=0)
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: n * PAGE}, new_reqs={req.request_id: kv.get_block_ids()}
        )
    )
    simulate_store_completion(sched, meta.store_event)

    again = Request(
        request_id="req-gpu-hit",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    free = {b: p.get_num_free_blocks() for b, p in sched.cpu_pools.pools.items()}
    assert sched.get_num_new_matched_tokens(again, n * PAGE) == (0, False)
    sched.update_state_after_alloc(
        again, KVCacheBlocks(blocks=([], [])), num_external_tokens=0
    )
    for b, pool in sched.cpu_pools.pools.items():
        assert all(block.ref_cnt == 0 for block in pool.blocks)
        assert pool.get_num_free_blocks() == free[b]


@pytest.mark.parametrize("draft", [False, True])
def test_kv_core_pools_same_ids(monkeypatch, draft):
    """Same config under the C++ core pools (VLLM_KV_CORE=1)."""
    monkeypatch.setenv("VLLM_KV_CORE", "1")
    vllm_config, cfg = _config(monkeypatch, draft=draft)
    sched, _ = _scheduler(vllm_config, cfg)
    assert sched.cpu_pools.single is (not draft)


@pytest.mark.parametrize("core", ["0", "1"])
def test_finished_request_held_for_draft_store(monkeypatch, core):
    """T21: the T15 hold compares the request's blocks with the in-flight
    stores in global ids. Scheduler block ids are pool ids, so a draft-pool
    store in flight (global id = base + pool id) must still hold the request
    until it lands."""
    monkeypatch.setenv("VLLM_KV_CORE", core)
    monkeypatch.setenv("VLLM_KV_HOST_CORE", core)
    vllm_config, cfg = _config(monkeypatch, draft=True)
    sched, gpu = _scheduler(vllm_config, cfg)
    fa_pool = gpu._block_pools[gpu._group_backings[FA]]
    draft_pool = gpu._block_pools[gpu._group_backings[DRAFT]]
    lo = sched.gpu_pools.base[gpu._group_backings[DRAFT]]

    n = 4
    req = make_request(num_blocks=n)
    fa_blocks = fa_pool.get_new_blocks(n)  # not hashed: never stored
    draft_blocks = _alloc(draft_pool, req, n, DRAFT)
    kv = KVCacheBlocks(blocks=(fa_blocks, draft_blocks))
    req.num_computed_tokens = n * PAGE
    sched.update_state_after_alloc(req, kv, num_external_tokens=0)
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: n * PAGE}, new_reqs={req.request_id: kv.get_block_ids()}
        )
    )
    assert meta.store_gpu_blocks and all(g >= lo for g in meta.store_gpu_blocks)

    held, _ = sched.request_finished_all_groups(req, kv.get_block_ids())
    assert held, "draft blocks in flight must hold the finished request"

    out = KVConnectorOutput(
        finished_recving=set(),
        kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
            completed_store_events={meta.store_event: sched._world_size}
        ),
    )
    sched.update_connector_output(out)
    assert out.finished_sending == {req.request_id}
    assert not sched.has_pending_stores()


def test_finished_request_stores_both_backings_in_their_own_pools(
    monkeypatch,
):
    """A finished request stores every block of every backing into the host
    pool that owns it. INT8 KV with sliding-window layers skipped on host
    (Glimmer) has two such backings; the finish stage must budget host
    capacity per backing, not by one pool free count."""
    monkeypatch.setenv("VLLM_KV_HOST_DRAFT_FRACTION", "0.6")
    vllm_config, cfg = _config(monkeypatch, draft=True)
    sched, gpu = _scheduler(vllm_config, cfg, capacity_blocks=16)
    fa_b = gpu._group_backings[FA]
    draft_b = gpu._group_backings[DRAFT]
    fa_pool = gpu._block_pools[fa_b]
    draft_pool = gpu._block_pools[draft_b]
    gpu_dr_lo = sched.gpu_pools.base[draft_b]
    cpu_fa_hi = sched.cpu_pools.base[fa_b] + len(
        sched.cpu_pools.pools[fa_b].blocks
    )
    # Both host pools comfortably hold the request below; the point is the
    # per-backing split, not exhaustion.
    assert sched.cpu_pools.num_free(fa_b) >= 4
    assert sched.cpu_pools.num_free(draft_b) >= 4

    n = 4
    req = make_request(num_blocks=n)
    fa_blocks = _alloc(fa_pool, req, n, FA)
    draft_blocks = _alloc(draft_pool, req, n, DRAFT)
    kv = KVCacheBlocks(blocks=(fa_blocks, draft_blocks))
    req.num_computed_tokens = n * PAGE
    sched.update_state_after_alloc(req, kv, num_external_tokens=0)
    sched.request_finished_all_groups(req, kv.get_block_ids())
    meta = sched.build_connector_meta(make_scheduler_output({}))
    pairs = list(zip(meta.store_gpu_blocks, meta.store_cpu_blocks))
    # Every block of both backings is stored.
    assert len(pairs) == 2 * n
    assert {
        g - sched.gpu_pools.base[fa_b] for g, _ in pairs if g < gpu_dr_lo
    } == {b.block_id for b in fa_blocks}
    assert {g - gpu_dr_lo for g, _ in pairs if g >= gpu_dr_lo} == {
        b.block_id for b in draft_blocks
    }
    for g, c in pairs:  # a pair never crosses backings
        assert (g >= gpu_dr_lo) == (c >= cpu_fa_hi)
    simulate_store_completion(sched, meta.store_event)


def test_finished_request_skips_the_full_backing_keeps_the_other(
    monkeypatch,
):
    """Only one backing host pool is full: the finished request drops the
    blocks of that backing, stores the other backing fully, and allocates
    nothing past the full pool free count. One pool free count is neither
    the limit nor the budget when host capacity is per backing."""
    monkeypatch.setenv("VLLM_KV_HOST_DRAFT_FRACTION", "0.6")
    vllm_config, cfg = _config(monkeypatch, draft=True)
    sched, gpu = _scheduler(vllm_config, cfg, capacity_blocks=16)
    fa_b = gpu._group_backings[FA]
    draft_b = gpu._group_backings[DRAFT]
    # Fill the FA host pool: the pre-fix budget read
    # cpu_block_pool.get_num_free_blocks(), and the coordinator pool
    # resolves to the first backing pool (FA here), so the old code
    # stored nothing at all.
    assert sched.cpu_block_pool is sched.cpu_pools.pools[fa_b]
    fa_pool = gpu._block_pools[fa_b]
    draft_pool = gpu._block_pools[draft_b]
    gpu_dr_lo = sched.gpu_pools.base[draft_b]
    cpu_fa_hi = sched.cpu_pools.base[fa_b] + len(
        sched.cpu_pools.pools[fa_b].blocks
    )
    # Fill + pin the whole FA host pool (pins live on the pool blocks).
    sched.cpu_pools.pools[fa_b].get_new_blocks(
        sched.cpu_pools.pools[fa_b].get_num_free_blocks()
    )
    assert sched.cpu_pools.num_free(fa_b) == 0

    n = 4
    req = make_request(num_blocks=n)
    fa_blocks = _alloc(fa_pool, req, n, FA)
    draft_blocks = _alloc(draft_pool, req, n, DRAFT)
    kv = KVCacheBlocks(blocks=(fa_blocks, draft_blocks))
    req.num_computed_tokens = n * PAGE
    sched.update_state_after_alloc(req, kv, num_external_tokens=0)
    sched.request_finished_all_groups(req, kv.get_block_ids())
    meta = sched.build_connector_meta(make_scheduler_output({}))
    pairs = list(zip(meta.store_gpu_blocks, meta.store_cpu_blocks))
    # Exactly the DRAFT blocks are stored; the full FA backing contributes
    # none, and no pair touches the full pool.
    assert len(pairs) == n
    assert {g - gpu_dr_lo for g, _ in pairs} == {
        b.block_id for b in draft_blocks
    }
    assert all(c >= cpu_fa_hi for _, c in pairs)
    assert sched.cpu_pools.num_free(fa_b) == 0
    simulate_store_completion(sched, meta.store_event)

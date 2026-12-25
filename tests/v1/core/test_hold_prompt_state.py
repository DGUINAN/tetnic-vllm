# SPDX-License-Identifier: Apache-2.0
"""VLLM_KV_HOLD_PROMPT_STATE: a running request keeps its newest in-prompt
GDN state out of the free queue so concurrent allocations cannot evict it."""

from types import SimpleNamespace

import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec


def _manager(monkeypatch, enabled="1", min_free_pct="15", num_blocks=20):
    monkeypatch.setenv("VLLM_KV_HOLD_PROMPT_STATE", enabled)
    monkeypatch.setenv("VLLM_KV_HOLD_PROMPT_STATE_MIN_FREE_PCT", min_free_pct)
    # #61452: mamba_cache_mode is POLICY (manager params), not a spec field.
    # canonical: tests/kernels/mamba/test_ssu_dispatch.py:158
    spec = MambaManager.layer_config(
        MambaSpec(
            block_size=4,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
        ),
        enable_prefix_caching=True,  # 12-09 merge: upstream dropped mamba_cache_mode as a manager param; 'align' = prefix caching on.
    )
    pool = BlockPool(num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=4)
    manager = MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )
    return manager, pool


def _hashed(pool, count):
    blocks = pool.get_new_blocks(count)
    for i, block in enumerate(blocks):
        block.block_hash = make_block_hash_with_group_id(BlockHash(bytes([i]) * 32), 0)
        block.block_hash_num_tokens = (i + 1) * 4
    return blocks


def _request(prompt_tokens):
    return SimpleNamespace(request_id="r", num_prompt_tokens=prompt_tokens)


def test_held_state_stays_off_free_queue_until_request_ends(monkeypatch):
    manager, pool = _manager(monkeypatch)
    older, newest, live = _hashed(pool, 3)
    manager.req_to_blocks["r"] = [older, newest, live]
    manager._hold_newest_prompt_blocks(_request(10), 3)
    assert manager._held_prompt_state["r"] == [newest]

    free_before = pool.get_num_free_blocks()
    manager.remove_skipped_blocks("r", processed_computed_tokens=12)
    assert older.ref_cnt == 0
    assert newest.ref_cnt == 1  # retired from the table, still held
    assert pool.get_num_free_blocks() == free_before + 1

    manager.free("r")
    assert newest.ref_cnt == 0
    assert not manager._held_prompt_state


def test_hold_moves_forward_and_ignores_states_past_the_prompt(monkeypatch):
    manager, pool = _manager(monkeypatch)
    first, second, past_prompt = _hashed(pool, 3)
    manager.req_to_blocks["r"] = [first, second, past_prompt]

    manager._hold_newest_prompt_blocks(_request(10), 1)
    assert manager._held_prompt_state["r"] == [first]
    manager._hold_newest_prompt_blocks(_request(10), 3)
    assert manager._held_prompt_state["r"] == [second]
    assert first.ref_cnt == 1
    assert second.ref_cnt == 2
    assert past_prompt.ref_cnt == 1


def test_holds_yield_when_the_pool_is_low(monkeypatch):
    manager, pool = _manager(monkeypatch, min_free_pct="50")
    state = _hashed(pool, 1)[0]
    manager.req_to_blocks["r"] = [state]
    manager._hold_newest_prompt_blocks(_request(10), 1)
    assert state.ref_cnt == 2

    filler = pool.get_new_blocks(pool.get_num_free_blocks() - 2)
    manager.new_step_starts()
    assert state.ref_cnt == 1
    assert not manager._held_prompt_state

    manager._hold_newest_prompt_blocks(_request(10), 1)
    assert not manager._held_prompt_state
    pool.free_blocks(filler)


def test_knob_off_leaves_behaviour_unchanged(monkeypatch):
    manager, _ = _manager(monkeypatch, enabled="0")
    assert manager._hold_prompt_state is False


def _swa_manager(monkeypatch, window=5, enabled="1"):
    monkeypatch.setenv("VLLM_KV_HOLD_SWA_WINDOW", enabled)
    # #61452: sliding_window is POLICY (manager params), not a spec field.
    # canonical pattern: tests/v1/core/test_single_type_kv_cache_manager.py
    spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=window,
    )
    pool = BlockPool(num_gpu_blocks=20, enable_caching=True, hash_block_size=4)
    # Tests dont exercise admission gating; large cap is a no-op.
    manager = SlidingWindowManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
        max_admission_blocks_per_request=10**9,
    )
    return manager, pool


def test_swa_hold_covers_the_pages_a_hit_needs_and_outlasts_the_request(monkeypatch):
    # window 5: a hit needs cover of 4 tokens, one 4-token page.
    manager, pool = _swa_manager(monkeypatch)
    assert manager._prompt_hold_pages() == 1
    older, boundary, past_prompt = _hashed(pool, 3)
    manager.req_to_blocks["r"] = [older, boundary, past_prompt]
    manager._hold_newest_prompt_blocks(_request(10), 3)
    assert manager._held_prompt_state["r"] == [boundary]
    assert boundary.ref_cnt == 2

    manager.free("r")
    assert older.ref_cnt == past_prompt.ref_cnt == 0
    assert boundary.ref_cnt == 1  # dropped next step, behind the request's pages
    manager.new_step_starts()
    assert boundary.ref_cnt == 0
    assert not manager._holds_to_release


def test_swa_refusal_also_releases_pending_holds(monkeypatch):
    manager, pool = _swa_manager(monkeypatch)
    state = _hashed(pool, 1)[0]
    manager.req_to_blocks["r"] = [state]
    manager._hold_newest_prompt_blocks(_request(10), 1)
    manager.free("r")
    manager.release_prompt_state_holds()
    assert state.ref_cnt == 0


def test_swa_knob_off(monkeypatch):
    manager, _ = _swa_manager(monkeypatch, enabled="0")
    assert manager._hold_prompt_state is False


def test_moved_junction_state_is_held_until_the_request_ends(monkeypatch):
    manager, pool = _manager(monkeypatch)
    moved = pool.get_new_blocks(1)[0]
    manager._hold_moved_state("r", moved)
    assert moved.ref_cnt == 2 and manager._held_prompt_state["r"] == [moved]
    manager.release_prompt_state_holds("r")
    assert moved.ref_cnt == 1 and "r" not in manager._held_prompt_state


def test_moved_state_is_not_held_when_the_pool_is_low(monkeypatch):
    manager, pool = _manager(monkeypatch, min_free_pct="99")
    moved = pool.get_new_blocks(1)[0]
    manager._hold_moved_state("r", moved)
    assert moved.ref_cnt == 1 and not manager._held_prompt_state

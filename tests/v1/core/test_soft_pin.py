# SPDX-License-Identifier: Apache-2.0
"""Soft pin of a preempted request's cached blocks (KV core S4b)."""

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id


def _pool_classes():
    classes = [BlockPool]
    try:
        from vllm.v1.core.kv_core_pool import CoreBlockPool

        import vllm._kv_core_C  # noqa: F401

        classes.append(CoreBlockPool)
    except ImportError:
        pass
    return classes


@pytest.fixture(params=_pool_classes(), ids=lambda c: c.__name__)
def pool(request, monkeypatch):
    monkeypatch.setenv("VLLM_PREEMPT_SOFT_PIN_STEPS", "8")
    return request.param(10, enable_caching=True, hash_block_size=16)


def _cached_blocks(pool, n, first_digest):
    blocks = pool.get_new_blocks(n)
    for i, block in enumerate(blocks):
        digest = (first_digest + i).to_bytes(4, "little") * 8
        key = make_block_hash_with_group_id(digest, 0)
        pool._insert_block_hash(key, block, num_tokens=16 * (i + 1))
    return blocks


def _ids(blocks):
    return [b.block_id for b in blocks]


def test_pinned_blocks_are_reused_after_every_other_free_block(pool):
    preempted = _cached_blocks(pool, 3, 0)  # 1, 2, 3
    finished = _cached_blocks(pool, 3, 10)  # 4, 5, 6
    pool.set_soft_pins(preempted, until=5)
    pool.free_blocks(reversed(preempted))
    pool.free_blocks(reversed(finished))  # freed later, but not pinned
    assert pool.get_num_soft_pinned() == 3
    assert pool.get_num_free_blocks() == 9  # pinned blocks still count
    assert _ids(pool.get_new_blocks(6)) == [7, 8, 9, 6, 5, 4]
    # Nothing else left: pinned blocks are evicted (soft), tail first.
    assert _ids(pool.get_new_blocks(1)) == [3]
    assert pool.get_num_soft_pinned() == 2


def test_a_prefix_hit_takes_a_pinned_block_and_clears_its_pin(pool):
    preempted = _cached_blocks(pool, 2, 0)
    pool.set_soft_pins(preempted, until=5)
    pool.free_blocks(reversed(preempted))
    pool.touch(preempted)  # the request resumes and hits its prefix
    assert pool.get_num_soft_pinned() == 0
    pool.free_blocks(reversed(preempted))  # finishes: plain LRU now
    assert pool.get_num_soft_pinned() == 0


def test_lapsed_pins_rejoin_the_lru_without_reordering(pool):
    preempted = _cached_blocks(pool, 2, 0)  # 1, 2
    pool.set_soft_pins(preempted, until=5)
    pool.free_blocks(reversed(preempted))
    assert pool.expire_soft_pins(4) == 0
    assert pool.expire_soft_pins(5) == 2
    later = _cached_blocks(pool, 1, 10)  # takes 3 (front of the list)
    pool.free_blocks(later)
    order = _ids(pool.free_block_queue.get_all_free_blocks())
    assert order[-3:] == [2, 1, 3]  # unpinned blocks append behind them now


def test_unhashed_and_lapsed_blocks_are_not_pinned(pool):
    plain = pool.get_new_blocks(1)
    cached = _cached_blocks(pool, 1, 0)
    pool.set_soft_pins(plain + cached, until=3)
    pool.expire_soft_pins(3)
    pool.free_blocks(plain + cached)
    assert pool.get_num_soft_pinned() == 0
    assert _ids(pool.free_block_queue.get_all_free_blocks())[0] == plain[0].block_id


def test_reset_prefix_cache_drops_pins(pool):
    blocks = _cached_blocks(pool, 2, 0)
    pool.set_soft_pins(blocks, until=100)
    pool.free_blocks(reversed(blocks))
    assert pool.reset_prefix_cache()
    assert pool.get_num_soft_pinned() == 0


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_PREEMPT_SOFT_PIN_STEPS", raising=False)
    for cls in _pool_classes():
        p = cls(6, enable_caching=True, hash_block_size=16)
        blocks = _cached_blocks(p, 2, 0)
        p.set_soft_pins(blocks, until=5)
        p.free_blocks(reversed(blocks))
        assert p.get_num_soft_pinned() == 0


def test_scheduler_pins_a_preempted_request_until_the_window_ends(monkeypatch):
    """The newest request is preempted; its cached prefix stays pinned for
    VLLM_PREEMPT_SOFT_PIN_STEPS scheduler steps, then rejoins the LRU."""
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    from .utils import create_requests, create_scheduler

    monkeypatch.setenv("VLLM_PREEMPT_SOFT_PIN_STEPS", "3")
    scheduler = create_scheduler(
        max_num_batched_tokens=512,
        block_size=16,
        num_blocks=13,  # 12 usable (block 0 is the null block)
        enable_prefix_caching=True,
    )
    # Distinct prompts (no shared prefix), 4 full blocks each: the pool is
    # full after the first step.
    reqs = create_requests(3, num_tokens=64, block_size=16)
    for r in reqs:
        scheduler.add_request(r)
    out = scheduler.schedule()
    # tetnic 11-08: dropped req_id_to_index from ModelRunnerOutput; vLLM #63373 removed the
    # field (rows follow req_ids order). Intent unchanged: same scheduler asserts below.
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[r.request_id for r in reqs],
            sampled_token_ids=[[0], [0], [0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    manager = scheduler.kv_cache_manager
    r2_blocks = manager.get_block_ids(reqs[2].request_id)[0]
    scheduler.schedule()
    assert reqs[2].status == RequestStatus.PREEMPTED
    # r2's 4 cached blocks were pinned; nothing else was free, so r0 and r1
    # each took one from the pinned tail (r2's last blocks). Its first two,
    # the prefix a resume hits, are still pinned at the very end.
    assert manager.num_soft_pinned() == 2
    free = manager.block_pool.free_block_queue.get_all_free_blocks()
    assert sorted(b.block_id for b in free[-2:]) == sorted(r2_blocks[:2])
    pinned_at = scheduler.current_step
    while scheduler.current_step < pinned_at + 3:
        scheduler.current_step += 1
        manager.expire_soft_pins(scheduler.current_step)
        assert manager.num_soft_pinned() == (
            2 if scheduler.current_step < pinned_at + 3 else 0
        )

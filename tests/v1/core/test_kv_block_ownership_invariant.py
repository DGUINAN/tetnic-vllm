# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Invariant: every detached-checkpoint acquire is released exactly once.

Regression guard for the upstream-merge double-free (merge regression 1):
the detached prefill-checkpoint subsystem (``prepare_prefill_checkpoint`` /
``_pending_prefill_checkpoints``, introduced by the vllm-main merge) can
release the same block twice when a consumer frees the handed-off block
WITHOUT first draining ``_pending_prefill_checkpoints`` — the
``new_step_starts`` sweep then releases the same acquire a second time.
Upstream's lax ``FreeKVCacheBlockQueue`` hides the bug (it re-inserts an
already-free-listed id, silently corrupting eviction order); tetnic's strict
free-list cross-check (``block_pool_ids`` release, the C++/py oracle) turns
it into ``RuntimeError: release of id N that is still on the free list``.
Upstream's own ``test_mamba_checkpoint_hash_maps_only_to_checkpoint_block``
had exactly this bug (it freed the returned block directly, without
draining) until the drain was added.

The fixture below wraps ``BlockPool.free_blocks`` / ``get_new_blocks`` in a
per-block accounting ledger: the pool may only free a block while it is
accounted as owned (an outstanding acquire reference). A second free of the
same block before it is re-acquired is the double release the invariant
excludes, and it fails here even when the C++ sidecar is unavailable. The
pool's own strict cross-check stays on throughout and catches the same bug
from the other side.
"""

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import Request


class FreeLedger:
    """Per-block ownership accounting for ``BlockPool`` acquires/frees.

    ``owned[id]`` counts outstanding acquire references. ``check_free``
    requires the block to be owned at free time and drops one reference;
    freeing an id with no outstanding reference is the exactly-once
    violation (double release).
    """

    def __init__(self) -> None:
        self.owned: dict[int, int] = {}
        self.frees: list[int] = []

    def acquire(self, block_id: int) -> None:
        assert self.owned.get(block_id, 0) == 0, (
            f"block id {block_id} acquired while still owned (ledger corrupt)"
        )
        self.owned[block_id] = 1

    def check_free(self, block_id: int) -> None:
        assert self.owned.get(block_id, 0) >= 1, (
            f"free of block id {block_id} with no outstanding acquire — "
            "exactly-once release invariant violated (double release)"
        )
        self.owned[block_id] -= 1
        self.frees.append(block_id)

    def assert_balanced(self, allowed_owned: set[int] | None = None) -> None:
        allowed = allowed_owned or set()
        outstanding = {i for i, n in self.owned.items() if n and i not in allowed}
        assert not outstanding, (
            f"blocks still owned after the scenario (released zero times): "
            f"{sorted(outstanding)}"
        )


@pytest.fixture
def free_ledger(monkeypatch):
    """Wrap ``BlockPool.free_blocks`` and ``get_new_blocks`` in the ledger.

    Returns the ledger; every ``BlockPool`` created during the test is
    covered because the wrap is on the class.
    """
    ledger = FreeLedger()
    orig_free = BlockPool.free_blocks
    orig_get_new = BlockPool.get_new_blocks

    def free_blocks(self, ordered_blocks, evict_first=False):
        for block in ordered_blocks:
            if not block.is_null:
                ledger.check_free(block.block_id)
        return orig_free(self, ordered_blocks, evict_first)

    def get_new_blocks(self, num_blocks):
        ret = orig_get_new(self, num_blocks)
        for block in ret:
            ledger.acquire(block.block_id)
        return ret

    monkeypatch.setattr(BlockPool, "free_blocks", free_blocks)
    monkeypatch.setattr(BlockPool, "get_new_blocks", get_new_blocks)
    yield ledger


def make_manager(pool: BlockPool) -> MambaManager:
    spec = MambaManager.layer_config(
        MambaSpec(block_size=128, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=1,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=16,
    )
    return MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=128,
    )


def make_request(request_id: str, num_tokens: int, block_size: int) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


def test_checkpoint_lifecycle_single_release(free_ledger):
    """The merge-regression sequence, modeled the way production does it:
    chunk 1 checkpoints, the consumer DRAINS the pending dict and frees the
    taken block (as the scheduler does), ``new_step_starts`` sweeps, chunk 2
    checkpoints again. Every acquire is released exactly once; the strict
    free-list cross-check stays on for the whole run."""
    init_none_hash(sha256)
    block_size = 128
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=128)
    manager = make_manager(pool)
    request = make_request("r", 6 * block_size + 50, block_size)

    def step(start, end):
        manager.get_num_blocks_to_allocate("r", end, [], start, start, end)
        manager.allocate_new_blocks("r", end, end)
        ckpt = manager.prepare_prefill_checkpoint(request, start, end)
        manager.cache_blocks(
            request,
            end,
            retention_interval=None,
            replay_boundaries=(5 * block_size,),
        )
        request.num_computed_tokens = end
        return ckpt

    first_chunk_blocks = 2
    first_ckpt = step(0, first_chunk_blocks * block_size)
    assert first_ckpt is not None
    # Drain (transfer the release), then free the taken block — exactly what
    # the scheduler does with take_mamba_prefill_checkpoints + the fence.
    taken = manager.take_pending_prefill_checkpoints()
    assert taken == {"r": first_ckpt}
    pool.free_blocks([blk for _, blk in taken.values()])
    # The sweep must be a no-op: the dict was drained.
    manager.new_step_starts()
    second = step(first_chunk_blocks * block_size, 6 * block_size + 50)
    assert second is not None
    taken2 = manager.take_pending_prefill_checkpoints()
    pool.free_blocks([blk for _, blk in taken2.values()])
    manager.new_step_starts()
    # The request's own blocks are still owned (never freed by the test);
    # every checkpoint block was released exactly once.
    free_ledger.assert_balanced(
        allowed_owned={b.block_id for b in manager.req_to_blocks["r"]}
    )
    assert free_ledger.frees.count(first_ckpt[1].block_id) == 1
    assert free_ledger.frees.count(second[1].block_id) == 1


def test_handoff_drain_releases_each_block_once(free_ledger):
    """Scheduler handoff: ``take_pending_prefill_checkpoints`` transfers the
    block; the scheduler frees it through the step fence. The step-start
    sweep must not release the taken block a second time."""
    init_none_hash(sha256)
    block_size = 128
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=128)
    manager = make_manager(pool)
    request = make_request("h", 4 * block_size + 16, block_size)
    manager.get_num_blocks_to_allocate("h", 2 * block_size, [], 0, 0, 2 * block_size)
    manager.allocate_new_blocks("h", 2 * block_size, 2 * block_size)
    ckpt = manager.prepare_prefill_checkpoint(request, 0, 2 * block_size)
    manager.cache_blocks(
        request, 2 * block_size, retention_interval=None, replay_boundaries=()
    )
    assert ckpt is not None
    taken = manager.take_pending_prefill_checkpoints()
    assert taken == {"h": ckpt}
    # The scheduler retains and frees through the step fence.
    pool.free_blocks([ckpt[1]])
    # The sweep must be a no-op for the taken block.
    manager.new_step_starts()
    assert free_ledger.frees.count(ckpt[1].block_id) == 1
    free_ledger.assert_balanced(
        allowed_owned={b.block_id for b in manager.req_to_blocks["h"]}
    )


def test_request_free_rollback_single_release(free_ledger):
    """Rollback: an un-drained checkpoint is released by
    ``pop_blocks_for_free`` (which pops the dict entry first); the later
    step-start sweep must not release it again."""
    init_none_hash(sha256)
    block_size = 128
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=128)
    manager = make_manager(pool)
    request = make_request("rb", 4 * block_size + 16, block_size)
    manager.get_num_blocks_to_allocate("rb", 2 * block_size, [], 0, 0, 2 * block_size)
    manager.allocate_new_blocks("rb", 2 * block_size, 2 * block_size)
    ckpt = manager.prepare_prefill_checkpoint(request, 0, 2 * block_size)
    manager.cache_blocks(
        request, 2 * block_size, retention_interval=None, replay_boundaries=()
    )
    assert ckpt is not None
    blocks = manager.pop_blocks_for_free("rb")
    pool.free_blocks(list(reversed(blocks)))
    manager.new_step_starts()
    assert free_ledger.frees.count(ckpt[1].block_id) == 1
    free_ledger.assert_balanced()


def test_free_without_draining_trips_ledger(free_ledger):
    """Negative control — the upstream test bug itself: free the handed-off
    block WITHOUT draining ``_pending_prefill_checkpoints``; the
    ``new_step_starts`` sweep then releases the same acquire a second time.
    The ledger must catch the double release (a lax free list would hide
    it; the strict cross-check raises RuntimeError instead)."""
    init_none_hash(sha256)
    block_size = 128
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=128)
    manager = make_manager(pool)
    request = make_request("nd", 4 * block_size + 16, block_size)
    manager.get_num_blocks_to_allocate("nd", 2 * block_size, [], 0, 0, 2 * block_size)
    manager.allocate_new_blocks("nd", 2 * block_size, 2 * block_size)
    ckpt = manager.prepare_prefill_checkpoint(request, 0, 2 * block_size)
    manager.cache_blocks(
        request, 2 * block_size, retention_interval=None, replay_boundaries=()
    )
    assert ckpt is not None
    # BUGGY consumer: free without draining (the pending entry survives).
    pool.free_blocks([ckpt[1]])
    # The sweep double-releases; the ledger must trip on the second free.
    with pytest.raises(AssertionError, match="exactly-once"):
        manager.new_step_starts()
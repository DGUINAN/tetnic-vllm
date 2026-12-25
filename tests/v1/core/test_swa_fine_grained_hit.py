# SPDX-License-Identifier: Apache-2.0
"""Sliding-window prefix hits that end inside a block (tetnic end-of-turn resume).

A hit at token `end` needs the blocks covering the `window - 1` tokens before
it: the block holding `end - 1` keyed at `end` (its own hash, or a partial
entry), earlier ones by their block-end hash; blocks left of the window null.
"""

import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

BLOCK, UNIT = 8, 2
SCALE = BLOCK // UNIT



def _setup(n_units):
    pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=UNIT)
    hashes = [BlockHash(bytes([i + 1]) * 32) for i in range(n_units)]
    return pool, hashes


def _key(hashes, idx):
    return make_block_hash_with_group_id(hashes[idx], 0)


def _register(pool, hashes, idx):
    block = pool.get_new_blocks(1)[0]
    block.block_hash = _key(hashes, idx)
    block.block_hash_num_tokens = (idx + 1) * UNIT
    pool.cached_block_hash_to_block.insert(_key(hashes, idx), block)
    return block


def _hit(pool, hashes, max_length, window):
    return SlidingWindowManager.find_longest_cache_hit(
        hashes, max_length, [0], pool, BLOCK,
        SlidingWindowManager.config(sliding_window=window),
        drop_eagle_block=False, alignment_tokens=UNIT)


def test_hit_ends_at_partial_entry_and_keeps_window_cover():
    pool, hashes = _setup(n_units=12)  # 24 tokens = 3 blocks
    b0 = _register(pool, hashes, 1 * SCALE - 1)   # block 0 (tokens 0..7)
    b1 = _register(pool, hashes, 2 * SCALE - 1)   # block 1 (tokens 8..15)
    tail = _register(pool, hashes, 2 * SCALE + 1)  # partial: tokens 16..19 of block 2
    (blocks,), length = _hit(pool, hashes, max_length=24, window=6)
    assert length == 20
    # window 6 needs tokens 15..19 -> blocks 1 and 2; block 0 is left of it
    assert blocks == [pool.null_block, b1, tail]
    assert b0 not in blocks


def test_missing_window_block_falls_back_to_an_earlier_boundary():
    pool, hashes = _setup(n_units=12)
    b0 = _register(pool, hashes, 1 * SCALE - 1)
    _register(pool, hashes, 2 * SCALE + 1)  # partial at 20, but block 1 missing
    (blocks,), length = _hit(pool, hashes, max_length=24, window=6)
    assert length == 8 and blocks == [b0]


def test_max_length_caps_the_hit():
    pool, hashes = _setup(n_units=12)
    _register(pool, hashes, 1 * SCALE - 1)
    b1 = _register(pool, hashes, 2 * SCALE - 1)
    _register(pool, hashes, 2 * SCALE + 1)
    (blocks,), length = _hit(pool, hashes, max_length=19, window=6)
    assert length == 16 and blocks[-1] is b1


def test_no_entries_means_no_hit():
    pool, hashes = _setup(n_units=8)
    (blocks,), length = _hit(pool, hashes, max_length=16, window=4)
    assert length == 0 and blocks == []


def test_copies_follow_their_backing_only(monkeypatch):
    """A draft-pool copy must not touch the main pool's block with the same id."""
    from types import SimpleNamespace

    import vllm.v1.worker.utils as wu
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_by_backing

    monkeypatch.setattr(wu, "async_tensor_h2d",
                        lambda a, device, **kw: torch.as_tensor(a, device=device))

    main = torch.arange(8 * 3, dtype=torch.float32).view(8, 3)
    draft = torch.arange(4 * 2, dtype=torch.float32).view(4, 2) + 100
    main_before = main.clone()
    tensors = [SimpleNamespace(layers=["fa"], backing_id=0, n=8),
               SimpleNamespace(layers=["draft"], backing_id=1, n=4)]
    cfg = SimpleNamespace(kv_cache_tensors=tensors, num_blocks_of=lambda t: t.n)
    ctx = {"fa": SimpleNamespace(kv_cache=main), "draft": SimpleNamespace(kv_cache=draft)}
    done = copy_kv_cache_blocks_by_backing(
        ctx, cfg, [KVCacheBlockCopy(src_block_id=1, dst_block_id=3, backing_id=1)])
    assert done
    assert torch.equal(draft[3], draft[1])
    assert torch.equal(main, main_before)


def test_single_backing_keeps_the_old_path():
    from types import SimpleNamespace

    from vllm.v1.worker.utils import copy_kv_cache_blocks_by_backing

    cfg = SimpleNamespace(kv_cache_tensors=[SimpleNamespace(layers=["fa"], backing_id=0)],
                          num_blocks_of=lambda t: 8)
    assert copy_kv_cache_blocks_by_backing({}, cfg, []) is False


def test_state_list_views_are_copied_too(monkeypatch):
    """GDN layers keep [conv, ssm] state views: both must follow the copy."""
    from types import SimpleNamespace

    import vllm.v1.worker.utils as wu
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_by_backing

    monkeypatch.setattr(wu, "async_tensor_h2d",
                        lambda a, device, **kw: torch.as_tensor(a, device=device))
    conv = torch.arange(8 * 2, dtype=torch.float32).view(8, 2)
    ssm = torch.arange(8 * 3, dtype=torch.float32).view(8, 3) + 50
    draft = torch.zeros(4, 2)
    tensors = [SimpleNamespace(layers=["gdn"], backing_id=0, n=8),
               SimpleNamespace(layers=["draft"], backing_id=1, n=4)]
    cfg = SimpleNamespace(kv_cache_tensors=tensors, num_blocks_of=lambda t: t.n)
    ctx = {"gdn": SimpleNamespace(kv_cache=[conv, ssm]),
           "draft": SimpleNamespace(kv_cache=draft)}
    assert copy_kv_cache_blocks_by_backing(
        ctx, cfg, [KVCacheBlockCopy(src_block_id=2, dst_block_id=6, backing_id=0)])
    assert torch.equal(conv[6], conv[2]) and torch.equal(ssm[6], ssm[2])

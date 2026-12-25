# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DFlashSlidingWindowManager (P2 port)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup, ManagerConfig


class TestDFlashParams:
    """DFlashSlidingWindowManager.Params defaults and formulas."""

    def test_defaults(self):
        cfg = DFlashSlidingWindowManager.config(sliding_window=256)
        p = cfg.params
        assert isinstance(p, DFlashSlidingWindowManager.Params)
        assert p.num_speculative_tokens == 0
        assert p.max_in_flight_steps == 1
        assert p.num_lookahead_tokens == 0
        assert p.sliding_window == 256
        assert p.extra_retained_tokens == 0

    def test_tail_tokens_formula(self):
        """tail_tokens = sliding_window + T * S"""
        cfg = DFlashSlidingWindowManager.config(
            sliding_window=128, num_speculative_tokens=4, max_in_flight_steps=2
        )
        assert cfg.params.tail_tokens == 128 + 4 * 2  # 136

    def test_tail_tokens_zero_speculative(self):
        """With T=0 (default), tail_tokens = sliding_window."""
        cfg = DFlashSlidingWindowManager.config(sliding_window=256)
        assert cfg.params.tail_tokens == 256


class TestDFlashMaxAdmission:
    """DFlashSlidingWindowManager.max_admission_blocks vs base."""

    def test_max_admission_blocks_zero_speculative(self):
        """With T=0, S=1, L=0:
        base = cdiv(min(256-1+0+0, 4096), 16) + 1 = cdiv(255,16)+1 = 16+1 = 17
        tail_blocks = cdiv(256+0+0, 16) + 1 = 17
        Result = min(17, (1+1)*17=34) = 17
        """
        cfg = DFlashSlidingWindowManager.config(sliding_window=256)
        block_size = 16
        result = DFlashSlidingWindowManager.max_admission_blocks(
            cfg, block_size, max_in_flight_tokens=0, max_model_len=4096
        )
        assert result == 17

    def test_max_admission_blocks_with_speculative(self):
        """With T=4, S=2, L=0: base unchanged (L=0), tail grows.
        base = cdiv(min(255, 4096), 16) + 1 = 17
        tail_tokens = 256 + 4*2 = 264 → tail_blocks = cdiv(264,16)+1 = 18
        Result = min(17, (2+1)*18=54) = 17 (base binds)
        """
        cfg = DFlashSlidingWindowManager.config(
            sliding_window=256, num_speculative_tokens=4, max_in_flight_steps=2
        )
        block_size = 16
        result = DFlashSlidingWindowManager.max_admission_blocks(
            cfg, block_size, max_in_flight_tokens=0, max_model_len=4096
        )
        assert result == 17

    def test_max_admission_blocks_large_window(self):
        """Large window: base = cdiv(1023,16)+1 = 65, tail = cdiv(1024,16)+1 = 65.
        Result = min(65, 2*65=130) = 65
        """
        cfg = DFlashSlidingWindowManager.config(sliding_window=1024)
        block_size = 16
        result = DFlashSlidingWindowManager.max_admission_blocks(
            cfg, block_size, max_in_flight_tokens=0, max_model_len=8192
        )
        assert result == 65

    def test_max_admission_blocks_lookahead_extends(self):
        """num_lookahead_tokens extends the in-flight budget for the base
        window calculation: super().max_admission_blocks is called with
        max_in_flight_tokens + L.
        base = cdiv(min(255+16, 4096), 16) + 1 = cdiv(271,16)+1 = 17+1 = 18
        tail_blocks = cdiv(256+0+16, 16) + 1 = 17+1 = 18
        Result = min(18, 2*18=36) = 18
        """
        cfg = DFlashSlidingWindowManager.config(
            sliding_window=256, num_lookahead_tokens=16
        )
        block_size = 16
        result = DFlashSlidingWindowManager.max_admission_blocks(
            cfg, block_size, max_in_flight_tokens=0, max_model_len=4096
        )
        assert result == 18


class TestDFlashFindLongestCacheHit:
    """DFlashSlidingWindowManager.find_longest_cache_hit with mock pool."""

    def _mock_pool(
        self,
        block_size: int,
        cached: bool,
    ) -> MagicMock:
        mock_pool = MagicMock(spec=BlockPool)
        mock_pool.hash_block_size = block_size
        null = MagicMock()
        null.is_null = True
        mock_pool.null_block = null
        if cached:
            cached_block = MagicMock()
            cached_block.is_null = False
            mock_pool.get_cached_block.side_effect = lambda h, gids: cached_block
        else:
            mock_pool.get_cached_block.return_value = None
        return mock_pool

    def test_no_hit(self):
        """No blocks cached → zero hit."""
        block_size = 4
        cfg = DFlashSlidingWindowManager.config(sliding_window=8)
        mock_pool = self._mock_pool(block_size, cached=False)

        result, num_tokens = DFlashSlidingWindowManager.find_longest_cache_hit(
            block_hashes=list(range(8)),
            max_length=8,
            kv_cache_group_ids=[0],
            block_pool=mock_pool,
            block_size=block_size,
            manager_config=cfg,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )
        assert num_tokens == 0

    def test_num_request_tokens_param_accepted(self):
        """num_request_tokens param is accepted and used to bound the search."""
        block_size = 4
        cfg = DFlashSlidingWindowManager.config(sliding_window=4)
        mock_pool = self._mock_pool(block_size, cached=False)

        # With num_request_tokens=4 and window=4:
        # first_block = max(4-4, 0) // 4 = 0
        # → search all 0..3 blocks, no hits → 0
        result_with_l, tokens_with_l = DFlashSlidingWindowManager.find_longest_cache_hit(
            block_hashes=list(range(16)),
            max_length=16,
            kv_cache_group_ids=[0],
            block_pool=mock_pool,
            block_size=block_size,
            manager_config=cfg,
            drop_eagle_block=False,
            alignment_tokens=block_size,
            num_request_tokens=4,
        )
        # Without num_request_tokens (defaults to max_length=16):
        # first_block = max(16-4, 0) // 4 = 3 — those prefix blocks are
        # credited as computed BEFORE the pool lookup runs, so the hit is
        # 3 blocks = 12 tokens even though the pool holds nothing.
        result_no_l, tokens_no_l = DFlashSlidingWindowManager.find_longest_cache_hit(
            block_hashes=list(range(16)),
            max_length=16,
            kv_cache_group_ids=[0],
            block_pool=mock_pool,
            block_size=block_size,
            manager_config=cfg,
            drop_eagle_block=False,
            alignment_tokens=block_size,
        )
        # The prefix count is credited before the pool lookup: L=4 →
        # first_block=0 → 0 tokens; L default (16) → first_block=3 → 12.
        # `num_request_tokens` bounds the search range as documented.
        assert tokens_with_l == 0
        assert tokens_no_l == 12


class TestDFlashReachableBlockMask:
    """DFlashSlidingWindowManager.reachable_block_mask."""

    def test_dense_returns_none(self):
        """retention_interval=None → dense → None."""
        cfg = DFlashSlidingWindowManager.config(sliding_window=64)

        result = DFlashSlidingWindowManager.reachable_block_mask(
            start_block=0,
            end_block=10,
            alignment_tokens=16,
            block_size=16,
            manager_config=cfg,
        )
        assert result is None

    def test_alignment_none_returns_none(self):
        """alignment_tokens=None → dense → None (even with retention)."""
        cfg = DFlashSlidingWindowManager.config(sliding_window=64)

        result = DFlashSlidingWindowManager.reachable_block_mask(
            start_block=0,
            end_block=10,
            alignment_tokens=None,
            block_size=16,
            manager_config=cfg,
            retention_interval=64,
        )
        assert result is None

    def test_sparse_boundary_tail(self):
        """retention_interval set + boundaries → sparse mask.

        window=64, block_size=16, boundary at token 128:
        hit_tokens = 128 (already aligned)
        first_read = max(128 + 1 - 64, 0) = 65
        j range: max(0, 65//16=4) to min(10, 128//16=8)
        → blocks 4, 5, 6, 7 marked True
        """
        cfg = DFlashSlidingWindowManager.config(sliding_window=64)

        result = DFlashSlidingWindowManager.reachable_block_mask(
            start_block=0,
            end_block=10,
            alignment_tokens=16,
            block_size=16,
            manager_config=cfg,
            retention_interval=64,
            reachable_boundaries=[128],
        )
        assert result is not None
        assert len(result) == 10
        assert result[4] is True
        assert result[5] is True
        assert result[6] is True
        assert result[7] is True
        assert result[0] is False
        assert result[3] is False
        assert result[8] is False
        assert result[9] is False

    def test_empty_boundaries_all_false(self):
        """retention set but no boundaries → all-False mask."""
        cfg = DFlashSlidingWindowManager.config(sliding_window=64)

        result = DFlashSlidingWindowManager.reachable_block_mask(
            start_block=0,
            end_block=5,
            alignment_tokens=16,
            block_size=16,
            manager_config=cfg,
            retention_interval=64,
            reachable_boundaries=[],
        )
        assert result is not None
        assert all(v is False for v in result)


def test_dflash_cache_hit_with_finer_hash_alignment():
    """tetnic (Marvin 12-15): with --prefix-match-unit below the drafter block
    size, the coordinator asks every group for hits at hash granularity
    (alignment_tokens < block_size). DFlash inherits fine-grained support from
    SlidingWindowManager, so its finder must answer that lookup rather than
    assert block alignment (the first request of a hybrid DFlash2 model died on
    `assert alignment_tokens % block_size == 0`). It answers exactly as the
    plain sliding-window finder does for the same blocks."""
    from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    hash_block_size, block_size = 2, 4
    pool = BlockPool(num_gpu_blocks=100, enable_caching=True,
                     hash_block_size=hash_block_size)
    block_hashes = [BlockHash(str(i).encode()) for i in range(4)]
    for block_hash, block in zip((block_hashes[1], block_hashes[3]),
                                 pool.blocks[10:12]):
        pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(block_hash, 0), block)

    def hit(manager_cls, config):
        return manager_cls.find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=8,
            kv_cache_group_ids=[0],
            block_pool=pool,
            block_size=block_size,
            manager_config=config,
            alignment_tokens=hash_block_size,
        )

    blocks, length = hit(DFlashSlidingWindowManager,
                         DFlashSlidingWindowManager.config(sliding_window=8))
    ref_blocks, ref_length = hit(SlidingWindowManager,
                                 SlidingWindowManager.config(sliding_window=8))
    assert length == ref_length == 8
    assert blocks[0] == ref_blocks[0] == pool.blocks[10:12]

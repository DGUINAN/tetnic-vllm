# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass

from vllm.v1.core.kv_cache_pages import rswa_gap_blocks
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup

__all__ = ["RSWAManager"]

class RSWAManager(FullAttentionManager):
    """KV cache manager for Reference Sliding Window Attention (R-SWA).

    When `num_prompt_tokens` is supplied to `remove_skipped_blocks`, frees
    gap blocks between the prefill tail and the current decode window.  This
    bounds per-request KV memory at O(prefix_len + rswa_window) instead of
    growing linearly with decode length.
    """

    @dataclass(frozen=True, kw_only=True)
    class Params(SingleTypeKVCacheManager.Params):
        rswa_window: int

    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        assert isinstance(self.manager_config.params, RSWAManager.Params)
        self.rswa_window: int = self.manager_config.params.rswa_window

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Free gap blocks that are no longer needed for attention.

        Gap = blocks entirely within
            [ceil(prefix_len / block_size) * block_size,
             max(prefix_len, processed_computed_tokens - rswa_window))

        Freed blocks are replaced with null_block in req_to_blocks so the
        block_table passed to FA4 is valid (null_block KV is all-zero;
        rswa_mask_mod marks gap positions as non-visible so FA4 skips them).
        """
        if num_prompt_tokens is None:
            super().remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            return

        # First block fully after the prefill boundary (cover of the prompt).
        # Last exclusive is prefix of the decode-window start; blocks before
        # that are evictable. Prefix for first frees a partial prompt page;
        # cover for last frees a page still in the window.
        first_gap_block, last_gap_block = rswa_gap_blocks(
            num_prompt_tokens,
            processed_computed_tokens,
            self.rswa_window,
            self.block_size,
        )
        self._remove_blocks_in_range(request_id, first_gap_block, last_gap_block)

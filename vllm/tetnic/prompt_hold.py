# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.request import Request

logger = init_logger(__name__)

class _PromptHoldMixin:
    """Keep a running request's resume point out of the free queue.

    A prefix hit needs every group to reach the same position. Pages a request
    has stopped using go to the free queue while it still runs, where other
    requests' allocations evict them, and one group's loss costs the whole
    hit. The hold is an extra reference on the newest hashed pages inside the
    prompt. It yields below ``VLLM_KV_HOLD_PROMPT_STATE_MIN_FREE_PCT`` of the
    pool (default 15), and to any request refused pages.
    """

    def _init_prompt_hold(self, enabled: bool) -> None:
        self._hold_prompt_state = enabled
        self._hold_min_free_pct = float(
            os.environ.get("VLLM_KV_HOLD_PROMPT_STATE_MIN_FREE_PCT", "15")
        )
        self._held_prompt_state: dict[str, list[KVCacheBlock]] = {}
        self._holds_to_release: list[KVCacheBlock] = []

    def _prompt_hold_pages(self) -> int:
        return 1

    def _hold_pool_is_low(self) -> bool:
        return (
            self.block_pool.get_num_free_blocks()
            < self.block_pool.num_gpu_blocks * self._hold_min_free_pct / 100
        )

    def _hold_newest_prompt_blocks(self, request: Request, end_idx: int) -> None:
        """Move this request's hold to its newest cached pages in the prompt.

        A page past the prompt end covers generated tokens the next turn's
        prompt need not repeat, so it cannot replace the one at the boundary.
        """
        blocks = self.req_to_blocks[request.request_id]
        wanted = self._prompt_hold_pages()
        newest: list[KVCacheBlock] = []
        for idx in range(end_idx - 1, -1, -1):
            block = blocks[idx]
            if (
                not block.is_null
                and block.block_hash is not None
                and block.block_hash_num_tokens is not None
                and block.block_hash_num_tokens <= request.num_prompt_tokens
            ):
                newest.append(block)
                if len(newest) == wanted:
                    break
        if not newest:
            return
        previous = self._held_prompt_state.pop(request.request_id, [])
        if not self._hold_pool_is_low():
            self.block_pool.retain(newest)
            self._held_prompt_state[request.request_id] = newest
        if previous:
            self.block_pool.free_blocks(previous)

    def _hold_moved_state(self, request_id: str, block: KVCacheBlock) -> None:
        """Also hold a state whose cache key just moved to a private copy (a
        running request's junction / prompt-tail state, copied before its own
        next step overwrites it). Nobody else references that copy, so without
        this other requests' allocations evict it before the next turn."""
        if not self._hold_prompt_state or block.is_null or self._hold_pool_is_low():
            return
        self.block_pool.retain([block])
        self._held_prompt_state.setdefault(request_id, []).append(block)

    def release_prompt_state_holds(self, request_id: str | None = None) -> None:
        """Drop one request's hold, or every hold when no request is given."""
        if request_id is not None:
            released = self._held_prompt_state.pop(request_id, [])
        else:
            released = [b for held in self._held_prompt_state.values() for b in held]
            self._held_prompt_state.clear()
            released += self._holds_to_release
            self._holds_to_release = []
        if released:
            self.block_pool.free_blocks(released)

    def _release_after_request_pages(self, request_id: str) -> None:
        """Queue the hold to drop at the next step, behind the pages the
        request is about to free, so it is the last of them to be evicted."""
        self._holds_to_release += self._held_prompt_state.pop(request_id, [])

    def _release_prompt_holds_if_low(self) -> None:
        if self._holds_to_release:
            released, self._holds_to_release = self._holds_to_release, []
            self.block_pool.free_blocks(released)
        if self._held_prompt_state and self._hold_pool_is_low():
            if os.environ.get("VLLM_KV_HOLD_LOG", "0") == "1":
                logger.warning(
                    "prompt holds yield (pool low): group %d, %d requests, free %d of %d",
                    self.kv_cache_group_id, len(self._held_prompt_state),
                    self.block_pool.get_num_free_blocks(), self.block_pool.num_gpu_blocks)
            self.release_prompt_state_holds()

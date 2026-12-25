# SPDX-License-Identifier: Apache-2.0
"""Soft pin for preempted requests' cached blocks (tetnic KV core S4b).

Design: progress-reports/2026-09-25-kv-core-cpp-design.md "S4". Python
oracle of ``csrc/kv_core/block_pool_core.h`` I6.

When a request is preempted its blocks go back to the free list, and every
later free lands behind them, so its prefix drifts to the front and is
evicted before it resumes (it then re-prefills from zero). A soft pin keeps
those blocks behind every other free block for ``VLLM_PREEMPT_SOFT_PIN_STEPS``
scheduler steps: they are still free (counted, and evicted when nothing else
is left), just reused last.

The free list gets two segments split by a mark node:
``[front .. main .. | mark | .. pinned ..]``. Everything vLLM appends goes
before the mark; hashed blocks freed while pinned go after it. Expiry moves
the mark forward, so the order of blocks never changes there.

``0`` (default) = off: the pool keeps vLLM's plain ``FreeKVCacheBlockQueue``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, KVCacheBlock


def soft_pin_steps() -> int:
    steps = int(os.environ.get("VLLM_PREEMPT_SOFT_PIN_STEPS", "0"))
    if steps < 0:
        raise ValueError(f"VLLM_PREEMPT_SOFT_PIN_STEPS must be >= 0, got {steps}")
    return steps


class SoftPinFreeQueue(FreeKVCacheBlockQueue):
    """Free queue with a pinned tail segment and per-block pin deadlines.

    ``pin_until`` holds the deadline (scheduler step) of held blocks marked by
    a preemption and of free blocks in the pinned segment; a free block has an
    entry iff it is in the pinned segment.
    """

    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        super().__init__(blocks)
        self.mark = KVCacheBlock(block_id=-2)
        tail = self.fake_free_list_tail
        self._link(tail.prev_free_block, self.mark)
        self._link(self.mark, tail)
        self.pin_until: dict[int, int] = {}
        self.now = 0
        self.num_pinned = 0

    @staticmethod
    def _link(a: KVCacheBlock | None, b: KVCacheBlock) -> None:
        assert a is not None
        a.next_free_block = b
        b.prev_free_block = a

    def _insert_before(self, pos: KVCacheBlock, blocks: list[KVCacheBlock]) -> None:
        last = pos.prev_free_block
        for block in blocks:
            if block.prev_free_block is not None or block.next_free_block is not None:
                raise RuntimeError(f"block {block.block_id} already free")
            self._link(last, block)
            last = block
        self._link(last, pos)
        self.num_free_blocks += len(blocks)

    # ---- vLLM's queue API: main segment, skipping the mark ----------------

    def popleft(self) -> KVCacheBlock:
        first = self.fake_free_list_head.next_free_block
        if first is self.mark:
            first = self.mark.next_free_block
        if first is None or first is self.fake_free_list_tail:
            raise ValueError("No free blocks available")
        self.remove(first)
        return first

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        assert self.num_free_blocks >= n
        return [self.popleft() for _ in range(n)]

    def remove(self, block: KVCacheBlock) -> None:
        super().remove(block)
        if self.pin_until.pop(block.block_id, None) is not None:
            self.num_pinned -= 1

    def append(self, block: KVCacheBlock) -> None:
        self._insert_before(self.mark, [block])

    def append_n(self, blocks: list[KVCacheBlock]) -> None:
        self._insert_before(self.mark, blocks)

    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        return [b for b in super().get_all_free_blocks() if b is not self.mark]

    def iter_blocks_after(self, cursor: KVCacheBlock | None) -> Iterator[KVCacheBlock]:
        for block in super().iter_blocks_after(cursor):
            if block is not self.mark:
                yield block

    # ---- soft pin ---------------------------------------------------------

    def set_pins(self, blocks: list[KVCacheBlock], until: int) -> None:
        for block in blocks:
            assert block.ref_cnt > 0, "soft pin needs a held block"
            if until > self.pin_until.get(block.block_id, until - 1):
                self.pin_until[block.block_id] = until

    def is_pinned(self, block: KVCacheBlock) -> bool:
        return self.pin_until.get(block.block_id, -1) > self.now

    def clear_pin(self, block: KVCacheBlock) -> None:
        """For a held block (its pin, if any, is not in the pinned segment)."""
        self.pin_until.pop(block.block_id, None)

    def append_pinned_n(self, blocks: list[KVCacheBlock]) -> None:
        self._insert_before(self.fake_free_list_tail, blocks)
        self.num_pinned += len(blocks)

    def expire(self, now: int) -> int:
        """Advance the clock; move the mark past lapsed pins, front to back,
        stopping at the first live one. Returns how many left the segment."""
        self.now = now
        moved = 0
        last = self.mark
        block = self.mark.next_free_block
        while (
            block is not None
            and block is not self.fake_free_list_tail
            and self.pin_until[block.block_id] <= now
        ):
            del self.pin_until[block.block_id]
            last = block
            moved += 1
            block = block.next_free_block
        if moved:
            self._link(self.mark.prev_free_block, self.mark.next_free_block)  # type: ignore[arg-type]
            after = last.next_free_block
            assert after is not None
            self._link(last, self.mark)
            self._link(self.mark, after)
            self.num_pinned -= moved
        return moved

    def reset_pins(self) -> None:
        now = self.now
        self.expire(2**63 - 1)
        self.now = now
        self.pin_until.clear()

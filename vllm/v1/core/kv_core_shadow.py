# SPDX-License-Identifier: Apache-2.0
"""Dual-run check of the tetnic C++ KV core against ``BlockPool``.

Stage S1a of progress-reports/2026-09-25-kv-core-cpp-design.md: the Python
``BlockPool`` stays authoritative (the oracle); a ``BlockPoolCore`` replays
every state change next to it and each call's outcome is compared (ids handed
out, blocks that reached ref 0, keys removed, free count). Every
``VLLM_KV_CORE_CHECK_EVERY`` operations (default 256; 1 = after every call)
the full state is compared: free-list order, every refcount, key presence.
Any mismatch raises ``KvCoreDesync``.

Enable with ``VLLM_KV_CORE_CHECK=1`` (lab only). Off, nothing is imported and
``BlockPool`` pays one ``is None`` test per call.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool

logger = init_logger(__name__)


class KvCoreDesync(RuntimeError):
    pass


def _split(key: bytes) -> tuple[bytes, int]:
    # BlockHashWithGroupId = hash bytes + 4-byte big-endian group id.
    return bytes(key[:-4]), int.from_bytes(key[-4:], "big")


class KvCoreShadow:
    def __init__(self, pool: BlockPool) -> None:
        from vllm._kv_core_C import BlockPoolCore

        self.pool = pool
        self.core = BlockPoolCore(pool.num_gpu_blocks, pool.enable_caching)
        self.every = max(1, int(os.environ.get("VLLM_KV_CORE_CHECK_EVERY", "256")))
        self.ops = 0
        self.full_checks = 0

    # ---- per-call replay -------------------------------------------------

    def get_new_blocks(self, ids: list[int]) -> None:
        # Called after BlockPool evicted the popped blocks' keys (the core
        # evicts none then: they were replayed through remove_keys).
        got, _ = self.core.get_new_blocks(len(ids))
        if list(got) != ids:
            self._fail(f"get_new_blocks: py {ids} core {list(got)}")
        self._step("get_new_blocks")

    def touch(self, ids: list[int]) -> None:
        self.core.touch(ids)
        self._step("touch")

    def retain(self, ids: list[int]) -> None:
        self.core.retain(ids)
        self._step("retain")

    def free_blocks(
        self, ids: list[int], py_zeros: list[int], evict_first: bool = False
    ) -> None:
        zeros = self.core.free_blocks(ids, evict_first)
        if sorted(zeros) != sorted(py_zeros):
            self._fail(f"free_blocks({ids}): zeros py {py_zeros} core {list(zeros)}")
        self._step("free_blocks")

    def unpin_blocks(self, ids: list[int], py_zeros: list[int]) -> None:
        zeros = self.core.unpin_blocks(ids)
        if sorted(zeros) != sorted(py_zeros):
            self._fail(f"unpin_blocks({ids}): zeros py {py_zeros} core {list(zeros)}")
        self._step("unpin_blocks")

    def set_soft_pins(self, ids: list[int], until: int) -> None:
        self.core.set_soft_pins(ids, until)
        self._step("set_soft_pins")

    def expire_soft_pins(self, now: int, py_moved: int) -> None:
        moved = self.core.expire_soft_pins(now)
        if moved != py_moved:
            self._fail(f"expire_soft_pins({now}): moved py {py_moved} core {moved}")
        self._step("expire_soft_pins")

    def insert_key(self, key: bytes, block, num_tokens: int | None) -> None:
        block_id = block.block_id
        if self.pool.blocks[block_id] is not block:
            self._fail(f"insert_key: block {block_id} is not owned by this pool")
        digest, group = _split(key)
        ntok = -1 if num_tokens is None else num_tokens
        if not self.core.insert_key(digest, group, block_id, ntok):
            self._fail(f"insert_key: block {block_id} already had the key")
        self._step("insert_key")

    def remove_keys(self, block_id: int, py_keys: list[bytes]) -> None:
        removed = self.core.remove_keys(block_id, True)
        got = sorted(h + g.to_bytes(4, "big") for h, g in removed)
        if got != sorted(bytes(k) for k in py_keys):
            self._fail(
                f"remove_keys({block_id}): py {len(py_keys)} keys, core {len(got)}"
                " (keys set outside BlockPool?)"
            )
        # No full check here: get_new_blocks evicts keys between Python's pop
        # and the core's, so the free lists differ until it returns.
        self._step("remove_keys", check=False)

    def reset_prefix_cache(self) -> None:
        if not self.core.reset_prefix_cache():
            self._fail("reset_prefix_cache refused by core, accepted by py")
        self._step("reset_prefix_cache")

    # ---- checks ----------------------------------------------------------

    def check_num_free(self, n: int) -> None:
        if self.core.num_free != n:
            self._fail(f"num_free py {n} core {self.core.num_free}")

    def _step(self, op: str, check: bool = True) -> None:
        self.ops += 1
        if check and self.ops % self.every == 0:
            self.full_check(op)

    def full_check(self, op: str = "explicit") -> None:
        pool = self.pool
        py_free = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
        if py_free != self.core.free_ids():
            first = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(py_free, self.core.free_ids()))
                    if a != b
                ),
                min(len(py_free), self.core.num_free),
            )
            self._fail(f"after {op}: free list differs at position {first}")
        if pool.get_num_soft_pinned() != self.core.num_soft_pinned:
            self._fail(
                f"after {op}: soft-pinned py {pool.get_num_soft_pinned()} "
                f"core {self.core.num_soft_pinned}"
            )
        by_block = pool.cached_block_hashes_by_block
        for blk in pool.blocks[1:]:
            b = blk.block_id
            if blk.ref_cnt != self.core.ref(b):
                self._fail(
                    f"after {op}: ref[{b}] py {blk.ref_cnt} core {self.core.ref(b)}"
                )
            py_has = blk.block_hash is not None or bool(by_block.get(b))
            if py_has != self.core.has_key(b):
                self._fail(f"after {op}: has_key[{b}] py {py_has}")
            if blk.block_hash is not None:
                digest, group = _split(blk.block_hash)
                if not self.core.contains(digest, group, b):
                    self._fail(f"after {op}: block {b} primary key missing in core")
        self.full_checks += 1

    def _fail(self, msg: str) -> None:
        raise KvCoreDesync(f"kv_core shadow (op {self.ops}): {msg}")


def maybe_shadow(pool: BlockPool) -> KvCoreShadow | None:
    if os.environ.get("VLLM_KV_CORE_CHECK", "0") != "1":
        return None
    shadow = KvCoreShadow(pool)
    logger.info(
        "kv_core shadow ON: pool of %d blocks, full check every %d ops",
        pool.num_gpu_blocks,
        shadow.every,
    )
    return shadow

# SPDX-License-Identifier: Apache-2.0
"""``BlockPool`` backed by the tetnic C++ KV core (``VLLM_KV_CORE=1``).

Stage S1b of progress-reports/2026-09-25-kv-core-cpp-design.md. The core
(``vllm._kv_core_C.BlockPoolCore``) owns the free/eviction list, refcounts,
the prefix index and the hit walks; there is no Python free queue, no
Python hash map and no packed id-pool mirror. ``KVCacheBlock`` objects stay
as the handles the managers pass around; ``ref_cnt`` reads the core, and
the primary ``block_hash`` is kept equal to the core's (readers outside the
pool use it), but every decision is the core's.

Code outside the pool reaches four attributes; each is a thin view:
``free_block_queue`` (free walk), ``cached_block_hash_to_block`` (lookups and
hit walks), ``cached_block_hashes_by_block`` (a block's extra keys) and
``_id_pool`` (host-tier store cursor).

The Python ``BlockPool`` stays as the oracle and kill switch (unset
``VLLM_KV_CORE``); S1a's shadow (``VLLM_KV_CORE_CHECK=1``) proved the core
replays it exactly.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Sequence

from vllm.distributed.kv_events import MEDIUM_GPU, AllBlocksCleared
from vllm.logger import init_logger
from vllm.v1.core.block_pool import _EVICT_DEBUG, BlockPool, block_owner
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.core.soft_pin import soft_pin_steps

logger = init_logger(__name__)


def kv_core_enabled() -> bool:
    return os.environ.get("VLLM_KV_CORE", "0") == "1"


def _split(key: bytes) -> tuple[bytes, int]:
    # BlockHashWithGroupId = hash bytes + 4-byte big-endian group id.
    return bytes(key[:-4]), int.from_bytes(key[-4:], "big")


def _join(digest: bytes, group: int) -> BlockHashWithGroupId:
    return make_block_hash_with_group_id(digest, group)


class _FreeQueueView:
    """Read-only free list in eviction order (debug dumps, offload walk)."""

    def __init__(self, pool: CoreBlockPool) -> None:
        self._pool = pool

    @property
    def num_free_blocks(self) -> int:
        return self._pool._core.num_free

    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        blocks = self._pool.blocks
        return [blocks[i] for i in self._pool._core.free_ids()]

    def iter_blocks_after(self, cursor: KVCacheBlock | None) -> Iterator[KVCacheBlock]:
        start = -1 if cursor is None else cursor.block_id
        blocks = self._pool.blocks
        for i in self._pool._core.ids_after(start, self._pool.num_gpu_blocks):
            yield blocks[i]


class _HashMapView:
    """Prefix lookups and hit walks, answered by the core's index."""

    def __init__(self, pool: CoreBlockPool) -> None:
        self._pool = pool

    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        b = self._pool._core.get_one(*_split(key))
        return None if b < 0 else self._pool.blocks[b]

    def contain(self, key: BlockHashWithGroupId, block_id: int) -> bool:
        digest, group = _split(key)
        return self._pool._core.contains(digest, group, block_id)

    def pop(self, key: BlockHashWithGroupId, block_id: int) -> KVCacheBlock | None:
        digest, group = _split(key)
        if not self._pool._core.remove_entry(digest, group, block_id):
            return None
        return self._pool.blocks[block_id]

    def __len__(self) -> int:
        return self._pool._core.num_keys

    @staticmethod
    def _packed(hashes: Sequence[bytes]) -> tuple[bytes, int]:
        return b"".join(hashes), (len(hashes[0]) if hashes else 32)

    def longest_fa(
        self,
        hashes: Sequence[bytes],
        groups: Sequence[int],
        page: int,
        alignment: int,
        max_tokens: int,
        eagle_drop: bool = False,
    ) -> tuple[list[list[int]], int]:
        return self._pool._core.longest_fa(
            *self._packed(hashes), list(groups), page, alignment, max_tokens, eagle_drop
        )

    def longest_mamba(
        self,
        hashes: Sequence[bytes],
        groups: Sequence[int],
        page: int,
        alignment: int,
        max_tokens: int,
        hash_stride: int | None = None,
    ) -> tuple[list[list[int]], int]:
        return self._pool._core.longest_mamba(
            *self._packed(hashes),
            list(groups),
            page,
            alignment,
            max_tokens,
            hash_stride or 0,
        )

    def longest_swa(
        self,
        hashes: Sequence[bytes],
        groups: Sequence[int],
        page: int,
        alignment: int,
        max_tokens: int,
        window_size: int,
        eagle_drop: bool = False,
    ) -> tuple[list[list[int]], int]:
        return self._pool._core.longest_swa(
            *self._packed(hashes),
            list(groups),
            page,
            alignment,
            max_tokens,
            window_size,
            eagle_drop,
        )


class _ExtraKeysView:
    """``block_id -> {extra keys}``: keys beyond a block's primary hash."""

    def __init__(self, pool: CoreBlockPool) -> None:
        self._pool = pool

    def _extras(self, block_id: int) -> list[BlockHashWithGroupId]:
        if self._pool.blocks[block_id].block_hash is None:
            return []
        return [_join(h, g) for h, g in self._pool._core.keys_of(block_id)[1:]]

    def get(self, block_id: int, default=None):
        extras = self._extras(block_id)
        return set(extras) if extras else default

    def __contains__(self, block_id: object) -> bool:
        return isinstance(block_id, int) and bool(self._extras(block_id))

    def __getitem__(self, block_id: int) -> set[BlockHashWithGroupId]:
        extras = self._extras(block_id)
        if not extras:
            raise KeyError(block_id)
        return set(extras)


class _StoreCursor:
    """The one ``_id_pool`` call the host tier makes (``ids_after``)."""

    def __init__(self, pool: CoreBlockPool) -> None:
        self._pool = pool

    def ids_after(self, cursor: int, limit: int) -> list[int]:
        return self._pool._core.ids_after(cursor, limit)


class _CoreBlock(KVCacheBlock):
    """``KVCacheBlock`` whose ref count is read from the core: the core is the
    only place refs change (ledger T8), so there is no Python mirror to drift
    when the per-request tables (S2.1) take and free blocks in C++."""

    __slots__ = ()

    @property  # type: ignore[override]
    def ref_cnt(self) -> int:
        return self.pool._core.ref(self.block_id)

    @ref_cnt.setter
    def ref_cnt(self, value: int) -> None:
        # The dataclass __init__ assigns ref_cnt=0 before `pool` is set.
        try:
            pool = self.pool
        except AttributeError:
            pool = None
        if value != (0 if pool is None else pool._core.ref(self.block_id)):
            raise AttributeError("ref_cnt is owned by the C++ KV core")


class CoreBlockPool(BlockPool):
    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        medium: str = MEDIUM_GPU,
    ):
        from vllm._kv_core_C import BlockPoolCore

        # Lookahead block hashes (#61589) come from the request in Python; the
        # core keys on them as opaque bytes. Kept here for the KV events.
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens

        assert isinstance(num_gpu_blocks, int) and num_gpu_blocks > 0
        self.num_gpu_blocks = num_gpu_blocks
        self.medium = medium
        self.enable_caching = enable_caching
        self.hash_block_size = hash_block_size
        self._core = BlockPoolCore(num_gpu_blocks, enable_caching)
        self.soft_pin = soft_pin_steps() > 0
        self.blocks: list[KVCacheBlock] = [
            _CoreBlock(idx, pool=self) for idx in range(num_gpu_blocks)
        ]
        self.null_block = self.blocks[0]  # sealed by the core
        self.null_block.is_null = True
        self.free_block_queue = _FreeQueueView(self)  # type: ignore[assignment]
        self.cached_block_hash_to_block = _HashMapView(self)  # type: ignore[assignment]
        self.cached_block_hashes_by_block = _ExtraKeysView(self)  # type: ignore[assignment]
        self._id_pool = _StoreCursor(self)  # type: ignore[assignment]
        # Mirrors the upstream ``BlockPool.__init__`` field of the same name
        # (block_pool.py: "Physical blocks whose cached KV/state contents are
        # populated by the current step (via CoW or forward()) and therefore
        # not yet materialized on device before this step's forward pass
        # starts."). Same type, same semantics: the shared ``BlockPool``
        # methods (``cache_full_blocks``, ``cache_partial_block``,
        # ``move_block_hashes``, ``is_block_unmaterialized``) mutate and read
        # it, and ``new_step_starts`` clears it — they run against this pool
        # too under ``VLLM_KV_CORE=1``, so the attribute must exist here with
        # the Python pool's shape (``set[int]`` of block ids).
        self._unmaterialized_block_ids: set[int] = set()
        self._shadow = None
        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue = []
        self.metrics_collector = metrics_collector
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}
        logger.info_once("kv_core: BlockPool state owned by the C++ core")

    # ---- prefix keys -------------------------------------------------------

    def _insert_block_hash(
        self,
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        num_tokens: int | None,
    ) -> None:
        assert self.blocks[block.block_id] is block, "block from another pool"
        digest, group = _split(block_hash_with_group_id)
        ntok = -1 if num_tokens is None else num_tokens
        if not self._core.insert_key(digest, group, block.block_id, ntok):
            return
        if block.block_hash is None:
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)

    def _remove_cached_block_hashes(
        self, block: KVCacheBlock
    ) -> list[BlockHashWithGroupId]:
        if block.block_hash is None:
            return []
        keys = [_join(h, g) for h, g in self._core.keys_of(block.block_id)]
        self._core.remove_keys(block.block_id)
        block.reset_hash()
        return keys

    # ---- allocation / refcount --------------------------------------------

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks > self._core.num_free:
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
        ids, evicted = self._core.get_new_blocks(
            num_blocks, self.enable_kv_cache_events
        )
        return self.adopt_new_blocks(ids, evicted)

    def adopt_new_blocks(
        self, ids: Sequence[int], evicted: Sequence[tuple[bytes, int]]
    ) -> list[KVCacheBlock]:
        """Python-side bookkeeping for blocks the core just handed out (here
        or inside the request tables): reuse watchers, metrics, the hash
        mirror of blocks whose keys the core evicted, removal events."""
        ret = [self.blocks[i] for i in ids]
        if self._reuse_watchers:
            self._notify_reuse(ret)
        metrics = self.metrics_collector
        for block in ret:
            if self.enable_caching:
                if metrics:
                    metrics.on_block_evicted(block)
                if block.block_hash is not None:
                    if _EVICT_DEBUG and (block.block_hash_num_tokens or 0) > 16000:
                        self._log_long_eviction(block)
                    block.reset_hash()
            if metrics:
                metrics.on_block_allocated(block)
        if evicted:
            self._emit_block_removed_events([_join(h, g) for h, g in evicted])
        return ret

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        ids = [b.block_id for b in blocks if not b.is_null]
        if ids:
            self._core.touch(ids)
        for block in blocks:
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def retain(self, blocks: Sequence[KVCacheBlock]) -> None:
        held = [b for b in blocks if not b.is_null]
        assert all(b.ref_cnt > 0 for b in held), "retain needs a held block"
        if held:
            self._core.retain([b.block_id for b in held])

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        local: list[KVCacheBlock] = []
        for block in ordered_blocks:
            pool = block_owner(block)
            if pool is not None and pool is not self:
                other_pools.setdefault(pool, []).append(block)
            elif not block.is_null:
                local.append(block)
        if local:
            self._core.free_blocks([b.block_id for b in local], evict_first)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks, evict_first=evict_first)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        # Upstream's free-queue reorder (stale Mamba prefix tips), in the core.
        self._core.deprioritize([b.block_id for b in blocks if not b.is_null])

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        block_list = list(blocks)
        for block in block_list:
            assert block.ref_cnt > 0 and not block.is_null
        if block_list:
            self._core.unpin_blocks([b.block_id for b in block_list])
        for block in block_list:
            self._reuse_watchers[block.block_id] = on_reuse

    # ---- soft pin (S4b) ----------------------------------------------------

    def set_soft_pins(self, blocks: Iterable[KVCacheBlock], until: int) -> None:
        if not self.soft_pin:
            return
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        local: list[int] = []
        for block in blocks:
            pool = block_owner(block)
            if pool is not None and pool is not self:
                other_pools.setdefault(pool, []).append(block)
            elif not block.is_null:
                local.append(block.block_id)
        if local:
            self._core.set_soft_pins(local, until)
        for pool, pool_blocks in other_pools.items():
            pool.set_soft_pins(pool_blocks, until)

    def expire_soft_pins(self, now: int) -> int:
        return self._core.expire_soft_pins(now) if self.soft_pin else 0

    def get_num_soft_pinned(self) -> int:
        return self._core.num_soft_pinned

    # ---- pool-wide ----------------------------------------------------------

    def reset_prefix_cache(self) -> bool:
        if not self._core.reset_prefix_cache():
            logger.warning(
                "Failed to reset prefix cache because some blocks (%d) are not "
                "freed yet",
                self.num_gpu_blocks - 1 - self._core.num_free,
            )
            return False
        if self._reuse_watchers:
            self._notify_reuse([self.blocks[i] for i in list(self._reuse_watchers)])
        for block in self.blocks:
            block.reset_hash()
        if self.metrics_collector:
            self.metrics_collector.reset()
        logger.info("Successfully reset prefix cache")
        if self.enable_kv_cache_events:
            self.kv_event_queue.append(AllBlocksCleared())
        return True

    def get_num_free_blocks(self) -> int:
        return self._core.num_free

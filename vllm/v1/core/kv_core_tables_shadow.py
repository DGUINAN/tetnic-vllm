# SPDX-License-Identifier: Apache-2.0
"""Lab parity check for the core tables on real traffic
(``VLLM_KV_CORE_TABLES_CHECK=1``, with ``VLLM_KV_CORE=1 VLLM_KV_CORE_TABLES=1``).

Stage S2.1 of progress-reports/2026-09-25-kv-core-cpp-design.md. The
scheduler talks to a proxy: every call that changes KV state runs on the
table-backed manager (whose results the scheduler uses) and on a Python-oracle
``KVCacheManager`` (Python ``BlockPool`` and managers) built from the same
arguments. Both hand out the same block ids for the same op stream (the core
replays the oracle's free order), so results are compared by id; every
``VLLM_KV_CORE_TABLES_CHECK_EVERY`` state-changing calls (default 64) the
whole state is compared: each live request's table and cached count per
group, every block's ref, each pool's free order and key count. Any
difference raises ``KvCoreDesync``. Lab only: it doubles the KV bookkeeping.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.kv_core_shadow import KvCoreDesync
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

logger = init_logger(__name__)


def tables_check_enabled() -> bool:
    return os.environ.get("VLLM_KV_CORE_TABLES_CHECK", "0") == "1"


def _pools(m: KVCacheManager) -> list[Any]:
    return list(dict.fromkeys(g.block_pool for g in m.coordinator.single_type_managers))


class _PoolProxy:
    """One primary block pool as seen by callers outside the manager: the
    scheduler's direct frees (``kv_cache_manager.block_pool``: deferred
    request frees, CoW retentions) and a KV connector's pins (store/load in
    flight, bound through ``coordinator.block_pool`` / ``_block_pools``).
    Ref changes run on the pool and on its oracle twin; reads go to the pool.
    Not a ``CoreBlockPool``, so a host tier under the shadow uses the Python
    transfer table, whose pins come through here."""

    def __init__(self, shadow: TablesShadow, pool: Any) -> None:
        self._shadow = shadow
        self._pool = pool
        self._oracle = shadow._oracle_pools[shadow._pool_index[id(pool)]]

    def free_blocks(
        self, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False
    ) -> None:
        blocks = list(ordered_blocks)
        self._pool.free_blocks(blocks, evict_first=evict_first)
        self._oracle.free_blocks(
            self._shadow.to_oracle(blocks), evict_first=evict_first
        )
        self._shadow.tick("block_pool.free_blocks")

    def touch(self, blocks) -> None:
        blocks = list(blocks)
        self._pool.touch(blocks)
        self._oracle.touch(self._shadow.to_oracle(blocks))
        self._shadow.tick("block_pool.touch")

    def retain(self, blocks) -> None:
        blocks = list(blocks)
        self._pool.retain(blocks)
        self._oracle.retain(self._shadow.to_oracle(blocks))
        self._shadow.tick("block_pool.retain")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pool, name)


class _CoordinatorProxy:
    """``kv_cache_manager.coordinator``: reads go to the primary; attribute
    writes (the scheduler sets ``external_hit_reprefill_tokens`` from its
    connector) go to both, so both place the same replay boundaries."""

    def __init__(self, shadow: TablesShadow) -> None:
        object.__setattr__(self, "_shadow", shadow)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        # isinstance() sees the primary coordinator's type, so callers that
        # branch on HybridKVCacheCoordinator behave as without the shadow.
        return type(self._shadow.primary.coordinator)

    @property
    def block_pool(self) -> _PoolProxy:
        return self._shadow.pool_proxy(self._shadow.primary.coordinator.block_pool)

    @property
    def _block_pools(self) -> dict[int, _PoolProxy]:
        return {
            b: self._shadow.pool_proxy(pool)
            for b, pool in self._shadow.primary.coordinator._block_pools.items()
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._shadow.primary.coordinator, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._shadow.primary.coordinator, name, value)
        setattr(self._shadow.oracle.coordinator, name, value)


class TablesShadow:
    def __init__(self, primary: KVCacheManager, build_oracle: Callable[[], KVCacheManager]):
        self.primary = primary
        saved = {k: os.environ.get(k) for k in ("VLLM_KV_CORE", "VLLM_KV_CORE_TABLES")}
        os.environ["VLLM_KV_CORE"] = "0"
        os.environ["VLLM_KV_CORE_TABLES"] = "0"
        try:
            self.oracle = build_oracle()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        assert primary.coordinator._core_tables is not None, "primary has no core tables"
        assert self.oracle.coordinator._core_tables is None
        self._pool_index = {id(p): i for i, p in enumerate(_pools(primary))}
        self._oracle_pools = _pools(self.oracle)
        self._pool_proxies: dict[int, _PoolProxy] = {}
        self.block_pool = self.pool_proxy(primary.block_pool)
        self.coordinator = _CoordinatorProxy(self)
        self.every = int(os.environ.get("VLLM_KV_CORE_TABLES_CHECK_EVERY", "64"))
        self.ops = 0
        self.full_checks = 0
        logger.warning("kv_core tables shadow ON: Python-oracle KV manager runs alongside")

    # ---- plumbing ------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        return getattr(self.primary, name)

    def pool_proxy(self, pool: Any) -> _PoolProxy:
        proxy = self._pool_proxies.get(id(pool))
        if proxy is None:
            proxy = self._pool_proxies[id(pool)] = _PoolProxy(self, pool)
        return proxy

    def to_oracle(self, blocks: Iterable[KVCacheBlock]) -> list[KVCacheBlock]:
        out = []
        for b in blocks:
            pool = self._oracle_pools[self._pool_index[id(b.pool)]] if b.pool else None
            out.append(pool.blocks[b.block_id] if pool is not None else b)
        return out

    def _oracle_kv_blocks(self, blocks: KVCacheBlocks | None) -> KVCacheBlocks | None:
        if blocks is None:
            return None
        if blocks.blocks is self.primary.empty_kv_cache_blocks.blocks:
            # allocate_slots tests identity with its own empty singleton.
            return self.oracle.empty_kv_cache_blocks
        o_mgrs = self.oracle.coordinator.single_type_managers
        return KVCacheBlocks(
            tuple(
                [o_mgrs[g].block_pool.blocks[b.block_id] for b in group]
                for g, group in enumerate(blocks.blocks)
            )
        )

    def _oracle_pool_keys(self, by_pool: dict[int, int]) -> dict[int, int]:
        return {
            id(self._oracle_pools[self._pool_index[pid]]): n
            for pid, n in by_pool.items()
        }

    def _fail(self, msg: str) -> None:
        raise KvCoreDesync(f"kv_core tables shadow (op {self.ops}): {msg}")

    def _same(self, what: str, a: Any, b: Any) -> None:
        if a != b:
            self._fail(f"{what}: core {a!r} vs oracle {b!r}")

    @staticmethod
    def _ids(blocks: KVCacheBlocks | None) -> Any:
        return None if blocks is None else [[b.block_id for b in g] for g in blocks.blocks]

    def tick(self, what: str) -> None:
        self.ops += 1
        if self.every > 0 and self.ops % self.every == 0:
            self.check_state(what)

    def check_state(self, what: str = "") -> None:
        self.full_checks += 1
        for i, (pa, pb) in enumerate(zip(_pools(self.primary), self._oracle_pools, strict=True)):
            if pa.get_num_free_blocks() != pb.get_num_free_blocks():
                self._fail(f"after {what}: pool {i} free {pa.get_num_free_blocks()} vs {pb.get_num_free_blocks()}")
            fa = [b.block_id for b in pa.free_block_queue.get_all_free_blocks()]
            fb = [b.block_id for b in pb.free_block_queue.get_all_free_blocks()]
            if fa != fb:
                self._fail(f"after {what}: pool {i} free order differs")
            ra = [b.ref_cnt for b in pa.blocks]
            rb = [b.ref_cnt for b in pb.blocks]
            if ra != rb:
                bad = [j for j, (x, y) in enumerate(zip(ra, rb)) if x != y][:5]
                self._fail(f"after {what}: pool {i} refs differ at {bad}")
            if len(pa.cached_block_hash_to_block) != len(pb.cached_block_hash_to_block):
                self._fail(f"after {what}: pool {i} key count differs")
        for g, (ma, mb) in enumerate(
            zip(
                self.primary.coordinator.single_type_managers,
                self.oracle.coordinator.single_type_managers,
                strict=True,
            )
        ):
            # Presence only matters where it is read (FA cascade prefix).
            if isinstance(mb, FullAttentionManager) and len(ma.req_to_blocks) != len(mb.req_to_blocks):
                self._fail(f"after {what}: group {g} live tables differ")
            for rid, blocks in mb.req_to_blocks.items():
                ta = [b.block_id for b in ma.req_to_blocks.get(rid, [])]
                tb = [b.block_id for b in blocks]
                if ta != tb:
                    self._fail(f"after {what}: {rid} group {g} table {ta} vs {tb}")
                if ma.num_cached_block.get(rid) != mb.num_cached_block.get(rid):
                    self._fail(f"after {what}: {rid} group {g} cached count {ma.num_cached_block.get(rid)} vs {mb.num_cached_block.get(rid)}")

    # ---- state-changing calls ---------------------------------------------------

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        a = self.primary.get_computed_blocks(request, max_cache_hit_length)
        b = self.oracle.get_computed_blocks(request, max_cache_hit_length)
        self._same("get_computed_blocks", (self._ids(a[0]), a[1:]), (self._ids(b[0]), b[1:]))
        self.tick("get_computed_blocks")
        return a

    def allocate_slots(self, request, num_new_tokens, num_new_computed_tokens=0,
                       new_computed_blocks=None, *args, **kwargs):
        a = self.primary.allocate_slots(
            request, num_new_tokens, num_new_computed_tokens, new_computed_blocks,
            *args, **kwargs)
        reserve = kwargs.get("pool_reserve")
        if reserve:
            # Keyed by id(pool): the admission reserve names the primary's
            # pools; the oracle must hold back the same amounts on its own.
            kwargs["pool_reserve"] = self._oracle_pool_keys(reserve)
        b = self.oracle.allocate_slots(
            request, num_new_tokens, num_new_computed_tokens,
            self._oracle_kv_blocks(new_computed_blocks), *args, **kwargs)
        self._same(f"allocate_slots {request.request_id}", self._ids(a), self._ids(b))
        self.tick("allocate_slots")
        return a

    def free(self, request) -> None:
        self.primary.free(request)
        self.oracle.free(request)
        self.tick("free")

    def soft_pin(self, request, until: int) -> None:
        self.primary.soft_pin(request, until)
        self.oracle.soft_pin(request, until)
        self.tick("soft_pin")

    def expire_soft_pins(self, step: int) -> None:
        self.primary.expire_soft_pins(step)
        self.oracle.expire_soft_pins(step)
        self._same(
            "num_soft_pinned",
            self.primary.num_soft_pinned(),
            self.oracle.num_soft_pinned(),
        )
        self.tick("expire_soft_pins")

    def pop_blocks_for_free(self, request):
        a = self.primary.pop_blocks_for_free(request)
        b = self.oracle.pop_blocks_for_free(request)
        # The scheduler frees `a` later through block_pool (mirrored there).
        self._same("pop_blocks_for_free", [x.block_id for x in a], [x.block_id for x in b])
        self.tick("pop_blocks_for_free")
        return a

    def _both(self, name: str, *args, compare: bool = True, **kwargs):
        a = getattr(self.primary, name)(*args, **kwargs)
        b = getattr(self.oracle, name)(*args, **kwargs)
        if compare:
            self._same(name, a, b)
        self.tick(name)
        return a

    def cache_blocks(self, *args, **kwargs):
        return self._both("cache_blocks", *args, **kwargs)

    def remove_skipped_blocks(self, *args, **kwargs):
        return self._both("remove_skipped_blocks", *args, **kwargs)

    def new_step_starts(self):
        return self._both("new_step_starts")

    def reset_prefix_cache(self):
        return self._both("reset_prefix_cache")

    def evict_blocks(self, *args, **kwargs):
        return self._both("evict_blocks", *args, **kwargs)

    def record_blocks_for_zeroing(self, *args, **kwargs):
        return self._both("record_blocks_for_zeroing", *args, **kwargs)

    def take_new_block_ids(self):
        return self._both("take_new_block_ids")

    def take_new_block_ids_by_group(self):
        return self._both("take_new_block_ids_by_group")

    def take_boundary_state_offloads(self):
        return self._both("take_boundary_state_offloads")

    def preempt_state_offloads(self, request):
        return self._both("preempt_state_offloads", request)

    def cache_preempt_tails(self, request):
        return self._both("cache_preempt_tails", request)

    def finalize_partial_tail_offloads(self, request):
        return self._both("finalize_partial_tail_offloads", request)

    def get_num_common_prefix_blocks(self, request_id):
        return self._both("get_num_common_prefix_blocks", request_id)

    def take_events(self):
        return self._both("take_events", compare=False)

    def growth_needs(self, request, base_tokens, ahead):
        a = self.primary.growth_needs(request, base_tokens, ahead)
        b = self.oracle.growth_needs(request, base_tokens, ahead)
        self._same("growth_needs", list(a.values()), list(b.values()))
        self.tick("growth_needs")
        return a

    def take_kv_cache_block_copies(self):
        a_copies, a_retained = self.primary.take_kv_cache_block_copies()
        b_copies, _ = self.oracle.take_kv_cache_block_copies()
        # The scheduler frees a_retained through block_pool (mirrored there).
        self._same("take_kv_cache_block_copies", a_copies, b_copies)
        self.tick("take_kv_cache_block_copies")
        return a_copies, a_retained

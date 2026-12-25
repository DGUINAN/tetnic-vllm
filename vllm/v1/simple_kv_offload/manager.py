# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side manager for SimpleCPUOffloadConnector."""

import contextlib
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields, replace
from enum import Enum, auto
from itertools import chain
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    MEDIUM_STORAGE,
    BlockRemoved,
    BlockStored,
    KVCacheEvent,
)
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_pages import clip_cover_hit_counts, full_pages
from vllm.v1.core.kv_cache_coordinator import (
    KVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    ExternalBlockHash,
    get_block_hash,
    get_group_id,
    is_mamba_group,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
    resolve_dcp_kv_block_size,
    to_event_extra_keys,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    SlidingWindowManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload.dest_map import map_external_hits_to_dest
from vllm.v1.simple_kv_offload.host_settings import host_tier_settings
from vllm.v1.simple_kv_offload.tier_pools import (
    TierPools,
    backing_bases,
    backing_num_blocks,
    host_blocks_per_backing,
    transfer_backings,
)
from vllm.v1.simple_kv_offload.store_admit import (
    ALREADY_CACHED as ADMIT_ALREADY,
    IN_FLIGHT as ADMIT_IN_FLIGHT,
    NOT_HASHED as ADMIT_NOT_HASHED,
    NULL_BLOCK as ADMIT_NULL,
    READY as ADMIT_READY,
    admit_store,
)
from vllm.v1.simple_kv_offload.transfer_table import (
    NO_EVENT,
    CoreTransferTable,
    PyTransferTable,
    make_transfer_table,
)
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.simple_kv_offload.sizing import gpu_total_bytes, num_offload_blocks
from vllm.v1.simple_kv_offload.metrics import (
    OUTCOME_TO_FIELD,
    MetricName,
    SimpleCPUOffloadStats,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import BlockHashList, KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)
# Lab debug (2026-10-05): S5d snapshot stage/register + resume lookup trace.
_S5D_DEBUG = os.environ.get("TETNIC_S5D_DEBUG", "0") == "1"


@dataclass
class BlockStoreMeta:
    """Per-block metadata snapshot for BlockStored event emission.

    Captured at store-prep time (when the Request is available) and kept per
    store event until async completion, where the Request is gone.
    """

    token_ids: list[int]
    parent_block_hash: ExternalBlockHash | None
    lora_id: int | None
    lora_name: str | None
    extra_keys: tuple[Any, ...] | None
    block_size: int | None = None
    lookahead_token_ids: list[int] | None = None


# NOTE: This per-request state is only used in eager mode.
@dataclass
class StoreRequestState:
    request: "Request"
    # Accumulated block IDs from scheduler_output via yield_req_data.
    block_ids: tuple[list[int], ...]
    # Per-group cursors tracking how many blocks have been stored/skipped.
    num_stored_blocks: list[int]


# (primary key, its token count, secondary keys) of a GPU block.
_BlockKeys = tuple[BlockHashWithGroupId, int | None, tuple[BlockHashWithGroupId, ...]]


class _StoreAdmission(Enum):
    READY = auto()
    NULL_BLOCK = auto()
    NOT_HASHED = auto()
    IN_FLIGHT = auto()
    ALREADY_CACHED = auto()


@dataclass
class BoundaryStoreStats:
    """Cumulative counters for boundary hand-off stores.

    Every branch that declines a hand-off is silent by design: the boundary is
    simply not offloaded and a later request misses. Without counters the only
    symptom is a lower cache hit rate with nothing in the logs, so each decline
    reason is counted and exposed through
    `SimpleCPUOffloadConnector.get_boundary_store_stats()`. Reset by
    `reset()`, which carries any not-yet-drained deltas; not otherwise
    cleared.
    """

    published: int = 0
    stored: int = 0
    dropped_cpu_full: int = 0
    dropped_request_gone: int = 0
    skipped_already_cached: int = 0
    skipped_in_flight: int = 0
    dropped_null_block: int = 0
    dropped_not_hashed: int = 0


class SimpleCPUOffloadScheduler:
    """Scheduler-side manager for CPU offloading."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: "KVCacheConfig | None",
        cpu_capacity_bytes: int,
        scheduler_block_size: int,
        hash_block_size: int,
        lazy_offload: bool = False,
        disk_capacity_bytes: int = 0,
        use_page_cache: bool = False,
        num_cpu_blocks: int | None = None,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        # When disk mode is active, the offload pool size is disk-based.
        offload_capacity = (
            disk_capacity_bytes if disk_capacity_bytes > 0 else cpu_capacity_bytes
        )
        self.enable_kv_cache_events = (
            vllm_config.kv_events_config is not None
            and vllm_config.kv_events_config.enable_kv_cache_events
        )
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        self.cp_world_size = dcp_world_size
        self.block_size = scheduler_block_size
        self.hash_block_size = hash_block_size
        self._sparse_retention = (
            vllm_config.cache_config.prefix_cache_retention_interval is not None
        )
        assert self.block_size % self.hash_block_size == 0
        # Derive a CPU KVCacheConfig from the GPU config and build a coordinator
        assert kv_cache_config is not None

        # Transfers carry global block ids (``tier_pools``): base[backing] +
        # pool id. Page-class pools without VLLM_KV_HOST_DRAFT keep the draft
        # slab out of transfer (enable_kv_transfer=False); its window is then
        # rebuilt by re-prefilling a tail after a host hit
        # (``_rebuild_tail_tokens``). With the draft transferable every
        # backing has a host pool and nothing is re-prefilled.
        backings = {
            getattr(t, "backing_id", 0) for t in kv_cache_config.kv_cache_tensors
        }
        self._multi_pool = len(backings) > 1
        self._transfer_backings = transfer_backings(kv_cache_config)
        if len(self._transfer_backings) > 1:
            if num_cpu_blocks is not None:
                raise ValueError(
                    "num_cpu_blocks sizes one host pool; page-class pools with "
                    "VLLM_KV_HOST_DRAFT=1 have one per backing"
                )
            self.cpu_kv_cache_config = self._derive_multi_backing_cpu_config(
                kv_cache_config, offload_capacity, self._transfer_backings
            )
        else:
            self.cpu_kv_cache_config = self._derive_cpu_config(
                kv_cache_config,
                offload_capacity,
                self._transfer_backings[0],
                num_cpu_blocks=num_cpu_blocks,
            )
        self._gpu_bases = backing_bases(kv_cache_config, self._transfer_backings)
        self._rebuild_tail_tokens = (
            self._draft_rebuild_tail_tokens(
                vllm_config, kv_cache_config, scheduler_block_size
            )
            if self._multi_pool
            else 0
        )
        self.num_cpu_blocks = sum(
            backing_num_blocks(self.cpu_kv_cache_config, b)
            for b in self._transfer_backings
        ) if len(self._transfer_backings) > 1 else self.cpu_kv_cache_config.num_blocks
        # STORE/LOAD/lazy watermark only for groups that have prefix
        # hashes. Scratch (kpool tail, QSA ring) has no hash; pairing
        # it with attention blocks is dest[0] class.
        self.prefix_cacheable_group_ids = frozenset(
            self.cpu_kv_cache_config.prefix_cacheable_group_ids
        )
        self.kv_event_medium = MEDIUM_STORAGE if disk_capacity_bytes > 0 else MEDIUM_CPU
        # Must track kv_event_medium.
        self._info_labelvalues: tuple[str, ...] = (
            "disk" if disk_capacity_bytes > 0 else "cpu",
            str(use_page_cache).lower(),
            str(lazy_offload).lower(),
            str(self.num_cpu_blocks),
        )
        # Find the full attention kv group for prefix cache matching.
        self.fa_gidx = -1
        for g_idx, g in enumerate(self.cpu_kv_cache_config.kv_cache_groups):
            if issubclass(g.manager_cls, FullAttentionManager):
                self.fa_gidx = g_idx
                break
        assert 0 <= self.fa_gidx < len(self.cpu_kv_cache_config.kv_cache_groups)
        logger.info(
            "SimpleCPUOffloadScheduler: Allocating %d offload blocks "
            "(%.2f GB, mode=%s, backend=%s)",
            self.num_cpu_blocks,
            offload_capacity / (1024**3),
            "lazy" if lazy_offload else "eager",
            "disk" if disk_capacity_bytes > 0 else "cpu",
        )

        spec_config = vllm_config.speculative_config
        num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        use_eagle_block_drop = (
            spec_config is not None
            and getattr(spec_config, "use_eagle_block_drop", bool)()
            and not num_hash_lookahead_tokens
        )
        self.cpu_coordinator: KVCacheCoordinator = get_kv_cache_coordinator(
            kv_cache_config=self.cpu_kv_cache_config,
            max_model_len=vllm_config.model_config.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            use_eagle=use_eagle_block_drop,
            enable_caching=True,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=1,
            scheduler_block_size=self.block_size,
            hash_block_size=self.hash_block_size,
            allow_partial_hash_hits=not lazy_offload,
            num_prefill_lookahead=vllm_config.num_prefill_lookahead_tokens,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        if self._multi_pool and len(self._transfer_backings) == 1:
            # The CPU tier never stores non-transfer groups; they must not
            # veto every hit.
            self.cpu_coordinator.restrict_hit_lookup(
                self.cpu_kv_cache_config.transfer_group_ids
            )
        self.group_block_sizes = self.cpu_coordinator.group_block_sizes
        # FA group's own resolved block_size; divides scheduler_block_size (the
        # LCM) but is NOT assumed to equal it.
        self.fa_block_size: int = self.group_block_sizes[self.fa_gidx]
        assert self.block_size % self.fa_block_size == 0
        self.cpu_block_pool: BlockPool = self.cpu_coordinator.block_pool
        cpu_pools = self.cpu_coordinator._block_pools
        self.cpu_pools = TierPools(
            {b: cpu_pools[b] for b in cpu_pools if b in self._transfer_backings}
            if len(self._transfer_backings) > 1
            else {self._transfer_backings[0]: self.cpu_block_pool},
            self.cpu_coordinator._group_backings
            if len(self._transfer_backings) > 1
            else [self._transfer_backings[0]] * len(self.group_block_sizes),
        )
        if len(self._transfer_backings) > 1:
            assert self.cpu_pools.base == backing_bases(
                self.cpu_kv_cache_config, self._transfer_backings
            ), "host pool ids must stack like the worker's host tensors"
        # GPU pools - bound after scheduler builds kv_cache_manager
        self._gpu_block_pool: BlockPool | None = None
        self.gpu_pools: TierPools | None = None

        # Every transfer in flight and the pins that keep both ends alive
        # (hit pins, loads, stores, T15 holds): ``transfer_table``. Built when
        # the GPU pools are bound; VLLM_KV_HOST_CORE=1 selects the C++ table.
        self.transfers: PyTransferTable | CoreTransferTable | None = None
        self._world_size = vllm_config.parallel_config.world_size

        # Pending (cpu_hit_blocks, hit_length, num_computed_tokens) tuples from
        # find_longest_cache_hit, awaiting update_state_after_alloc(); the
        # table pins the blocks meanwhile. ``num_computed_tokens`` is the local
        # prefix the hit was resolved against; the load path needs it to place
        # external blocks and must not re-derive it from block metadata.
        self._pending_cpu_hits: dict[
            str, tuple[tuple[list[KVCacheBlock], ...], int, int]
        ] = {}
        # Eager mode: local prefix length from get_num_new_matched_tokens(),
        # whose CPU copy update_state_after_alloc() refreshes.
        self._pending_local_hits: dict[str, int] = {}

        # Store metadata
        self._lazy_mode = lazy_offload
        if self._lazy_mode and len(self._transfer_backings) > 1:
            raise ValueError(
                "SimpleCPU lazy offload walks one GPU free queue; it does not "
                "support several transferable backings (VLLM_KV_HOST_DRAFT=1)."
            )
        if self._lazy_mode:
            self._target_free = self._estimate_lazy_target_blocks(
                kv_cache_config,
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.cp_world_size,
            )
        else:
            self._target_free = 0
        # KV-event payloads of dispatched store events (index-parallel with the
        # event's block ids), and of finish-time stores staged for the next one.
        self._store_meta: dict[int, list[dict[BlockHashWithGroupId, BlockStoreMeta]]] = {}
        self._finished_store_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] = []
        # Eager mode only: per-request positional store cursors (block
        # selection stays here; the table only tracks what is in flight).
        self._reqs_to_store: dict[str, StoreRequestState] = {}
        # Worker waits for in-flight transfers on preemption steps (knob).
        self._preempt_flush = host_tier_settings().preempt_flush
        # S5d: a preempted request's unstored pages and resume state go to
        # host ("async": pinned until stored; "sync": copied before the
        # forward). GPU ids whose async snapshot store is not done yet.
        self._preempt_snapshot = (
            "off" if self._lazy_mode else host_tier_settings().preempt_snapshot
        )
        self._preempt_pins: set[int] = set()
        # Sync snapshots: keys/event payloads captured at staging, per event.
        self._snapshot_staged_keys: list[_BlockKeys] = []
        self._snapshot_staged_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] = []
        self._snapshot_keys: dict[int, list[_BlockKeys]] = {}
        self.preempt_snapshot_blocks = 0
        self.boundary_store_stats = BoundaryStoreStats()
        # Interval stats state drained by get_stats()
        self._boundary_stats_snapshot = BoundaryStoreStats()
        self._interval_load_blocks_completed = 0

    @staticmethod
    def _derive_multi_backing_cpu_config(
        gpu_config: "KVCacheConfig",
        cpu_capacity_bytes: int,
        backings: list[int],
    ) -> "KVCacheConfig":
        """Host config with one pool per transferable backing (the draft slab
        too): each tensor keeps its backing id and gets that backing's host
        block count (``host_blocks_per_backing``), so the host coordinator
        builds the same page classes as the GPU."""
        from vllm.v1.kv_cache_interface import KVCacheTensor

        per_backing = host_blocks_per_backing(
            gpu_config,
            cpu_capacity_bytes,
            backings,
            host_tier_settings().draft_fraction,
        )
        cpu_tensors = []
        for t in gpu_config.kv_cache_tensors:
            b = getattr(t, "backing_id", 0)
            if t.host_resident or b not in per_backing:
                continue
            n_gpu = gpu_config.num_blocks_of(t)
            cpu_tensors.append(
                KVCacheTensor(
                    size=t.size // n_gpu * per_backing[b],
                    layers=list(t.layers),
                    # Scheduler-side bookkeeping only (as in _derive_cpu_config):
                    # the worker lays out its own host tensors.
                    layer_stride=t.layer_stride,
                    block_stride=t.block_stride,
                    offset=t.offset,
                    backing_id=b,
                )
            )
        # Per-pool block counts live on the config (KVCacheConfig.num_blocks_of
        # reads backing_num_blocks); KVCacheTensor has no num_blocks field, so
        # the earlier per-tensor kwarg raised TypeError on this path (12-08 fix).
        return replace(
            gpu_config,
            num_blocks=per_backing[backings[0]],
            backing_num_blocks=dict(per_backing),
            kv_cache_tensors=cpu_tensors,
        )

    @property
    def rebuild_tail_tokens(self) -> int:
        """Tokens a host hit leaves for re-prefill (see ``_draft_rebuild_tail_tokens``)."""
        return self._rebuild_tail_tokens

    @staticmethod
    def _draft_rebuild_tail_tokens(
        vllm_config: VllmConfig,
        gpu_config: "KVCacheConfig",
        scheduler_block_size: int,
    ) -> int:
        """Tokens a host hit must leave for re-prefill so non-transfer groups
        (the draft window) are rebuilt on the accelerator. 0 when all
        prefix-cacheable groups transfer."""
        from vllm.v1.core.kv_cache_pages import need_pages

        transfer = set(gpu_config.transfer_group_ids)
        tail = 0
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        for gid, group in enumerate(gpu_config.kv_cache_groups):
            if gid in transfer or group.host_resident or not group.prefix_cacheable:
                continue
            # 12-08 merge: specs no longer carry the policy (#61452); the window
            # comes from the group's manager (reach = sliding_window - 1 + any
            # extra retained tokens).
            if issubclass(group.manager_cls, SlidingWindowManager):
                pages = need_pages(group.sliding_window_reach, group.block_size) + 1
                tail = max(tail, pages * group.block_size)
            else:
                # Not window-bounded: nothing short of a full recompute rebuilds it.
                tail = max(tail, vllm_config.model_config.max_model_len)
        return need_pages(tail, scheduler_block_size) * scheduler_block_size

    @staticmethod
    def _derive_cpu_config(
        gpu_config: "KVCacheConfig",
        cpu_capacity_bytes: int,
        transfer_backing: int | None = None,
        num_cpu_blocks: int | None = None,
    ) -> "KVCacheConfig":
        """Derive the CPU block pool's KVCacheConfig from the GPU config: the
        same kv_cache_groups, and as many blocks as the capacity holds for the
        pipeline stage with the largest blocks.

        An explicit `num_cpu_blocks` is checked against that capacity."""
        local_capacity = cpu_capacity_bytes // gpu_config.max_stage_bytes_per_block
        if num_cpu_blocks is None:
            num_cpu_blocks = num_offload_blocks(gpu_config, cpu_capacity_bytes)
        elif (
            type(num_cpu_blocks) is not int or not 0 < num_cpu_blocks <= local_capacity
        ):
            raise ValueError(
                f"num_cpu_blocks={num_cpu_blocks!r} must be between 1 and "
                f"local offload capacity {local_capacity}"
            )
        return replace(gpu_config, num_blocks=num_cpu_blocks)

    @staticmethod
    def _estimate_lazy_target_blocks(
        kv_cache_config: "KVCacheConfig",
        max_num_batched_tokens: int,
        cp_world_size: int = 1,
    ) -> int:
        """GPU blocks to keep available (free/offloaded) per step in lazy mode."""
        WATERMARK_RATIO = 1.0  # Reserve larger space to avoid running out of GPU blocks
        target = 0
        for g in kv_cache_config.kv_cache_groups:
            block_size = resolve_dcp_kv_block_size(g, cp_world_size)
            if not g.prefix_cacheable:
                # Bounded-replay SWA (DSV4.1) is never offloaded, but its blocks for
                # each scheduled token come from the same free queue.
                if isinstance(g.manager_config.params, SlidingWindowManager.Params):
                    target += cdiv(max_num_batched_tokens, block_size)
            elif is_mamba_group(g):
                target += 2
            elif isinstance(p := g.manager_config.params, SlidingWindowManager.Params):
                target += cdiv(p.sliding_window, block_size) + 1
            else:
                target += cdiv(max_num_batched_tokens, block_size)
        return int(target * (1 + WATERMARK_RATIO))

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        """Bind the (single) GPU transfer pool. Called by Scheduler after
        kv_cache_manager is ready; page-class pools use ``bind_gpu_pools``."""
        assert len(self._transfer_backings) == 1, (
            "several transferable backings: bind the coordinator's pools"
        )
        self._gpu_block_pool = gpu_block_pool
        b = self._transfer_backings[0]
        self.gpu_pools = TierPools({b: gpu_block_pool}, [b] * len(self.group_block_sizes))
        self._bind_transfers()

    def _bind_transfers(self) -> None:
        assert self.gpu_pools is not None
        assert self.transfers is None, "GPU pools bound twice"
        self.transfers = make_transfer_table(
            self.gpu_pools, self.cpu_pools, self._world_size, lazy=self._lazy_mode
        )

    @property
    def _t(self) -> "PyTransferTable | CoreTransferTable":
        assert self.transfers is not None, "GPU pools not bound"
        return self.transfers

    def bind_gpu_pools(self, gpu_coordinator) -> None:
        """Bind every transferable backing's GPU pool from the coordinator."""
        if len(self._transfer_backings) == 1:
            self.bind_gpu_block_pool(gpu_coordinator.block_pool)
            return
        pools = gpu_coordinator._block_pools
        self.gpu_pools = TierPools(
            {b: pools[b] for b in self._transfer_backings},
            gpu_coordinator._group_backings,
        )
        assert self.gpu_pools.base == self._gpu_bases, (
            "GPU pool ids must stack like the worker's GPU regions"
        )
        self._gpu_block_pool = gpu_coordinator.block_pool
        self._bind_transfers()

    def _gpu_pool_block(self, gpu_block_id: int | None):
        """GPU block of a global id; None for dummy idx=-1 / out of range."""
        assert self.gpu_pools is not None
        if not self.gpu_pools.valid(gpu_block_id):
            return None
        return self.gpu_pools.block(int(gpu_block_id))

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Return (num_new_tokens, is_async) from consecutive CPU cache hits."""
        # Pins found CPU blocks so they survive LRU eviction until
        # update_state_after_alloc() consumes them. Any pin from an earlier
        # call on the same request (e.g. retry after a failed allocate_slots)
        # is dropped first.
        self._pending_cpu_hits.pop(request.request_id, None)
        self._t.release_hit(request.request_id)
        self._pending_local_hits.pop(request.request_id, None)

        if request.skip_reading_external_kv:
            return 0, False

        if num_computed_tokens and not self._lazy_mode:
            # Refreshed at admission: a request waiting for blocks repeats
            # this lookup every step.
            self._pending_local_hits[request.request_id] = num_computed_tokens

        if num_computed_tokens % self.block_size != 0:
            # Transfers are whole-block copies, so an external suffix cannot
            # start in the middle of a destination block. When the GPU-side
            # coordinator also serves fine-grained hits, the local prefix can
            # land on a hash boundary that is not a scheduler-block boundary;
            # such a request keeps its local hit and skips the external one.
            logger.warning_once(
                "SimpleCPU external lookup requires scheduler-block-aligned "
                "local tokens, got %d tokens with scheduler block size %d.",
                num_computed_tokens,
                self.block_size,
            )
            return 0, False

        # Suffix-relative chunk boundaries must match absolute token positions.
        for group_id in self.prefix_cacheable_group_ids:
            config = self.cpu_kv_cache_config.kv_cache_groups[group_id].manager_config
            if (
                isinstance(config.params, ChunkedLocalAttentionManager.Params)
                and num_computed_tokens % config.params.attention_chunk_size
            ):
                return 0, False

        num_skipped_hashes = num_computed_tokens // self.hash_block_size
        remaining_hashes = request.block_hashes[num_skipped_hashes:]

        if not remaining_hashes:
            return 0, False
        # Must recompute at least the last token, matching the logic in
        # kv_cache_manager.get_computed_blocks().
        max_hit_len = (
            request.num_tokens - 1 - num_computed_tokens - self._rebuild_tail_tokens
        )
        if max_hit_len <= 0:
            return 0, False
        cpu_hit_blocks, hit_length, num_uncached = (
            self.cpu_coordinator.find_longest_cache_hit(remaining_hashes, max_hit_len)
        )
        if _S5D_DEBUG and request.num_preemptions:
            coord = self.cpu_coordinator
            coord._s5d_trace = []
            try:
                _, py_len, _ = coord._find_longest_cache_hit_python(
                    remaining_hashes, max_hit_len
                )
            finally:
                trace, coord._s5d_trace = coord._s5d_trace, None
            first = [
                "".join(
                    "H"
                    if self.cpu_pools.pool_of_group(g).cached_block_hash_to_block.get_one_block(
                        make_block_hash_with_group_id(h, g)
                    )
                    else "."
                    for h in remaining_hashes[: min(len(remaining_hashes), 4 * self.block_size // self.hash_block_size)]
                )
                for g in range(len(self.cpu_kv_cache_config.kv_cache_groups))
            ]
            logger.warning(
                "TETNIC_S5D_LOOKUP %s computed=%d tokens=%d preempts=%d bs=%d hbs=%d "
                "hashes=%d max_hit=%d hit=%d py_hit=%d trace=%s presence=%s req_hashes=%s",
                request.request_id, num_computed_tokens, request.num_tokens,
                request.num_preemptions, self.block_size, self.hash_block_size,
                len(remaining_hashes), max_hit_len, hit_length, py_len, trace, first,
                [bytes(h).hex()[:16] for h in remaining_hashes[:3]],
            )
        # Pin the junction where a sparse group cut the CPU hit, matching local
        # lookup so recomputation retains and offloads state at the fork point.
        junction = num_computed_tokens + hit_length + num_uncached
        if (
            num_uncached
            and self._sparse_retention
            and junction > request.shared_prefix_boundary
        ):
            request.shared_prefix_boundary = junction

        if hit_length > 0:
            self._t.pin_hit(
                request.request_id,
                [
                    [
                        self.cpu_pools.gid_of_group(g, blk.block_id)
                        for blk in grp
                        if not blk.is_null
                    ]
                    for g, grp in enumerate(cpu_hit_blocks)
                ],
            )
            self._pending_cpu_hits[request.request_id] = (
                cpu_hit_blocks,
                hit_length,
                num_computed_tokens,
            )
            return hit_length, True
        return 0, False

    # TODO(yifan): this API now only matches the suffix part of the prefix cache. A more
    # general API should scan blocks in both GPU and CPU block pool in a single pass.
    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        req_id = request.request_id
        block_ids_by_group = blocks.get_block_ids()
        num_groups = len(block_ids_by_group)

        # Store tracking (eager mode only). Register the request;
        # block IDs are accumulated from scheduler_output in
        # _prepare_eager_store_specs via yield_req_data.
        if not self._lazy_mode and req_id not in self._reqs_to_store:
            self._reqs_to_store[req_id] = StoreRequestState(
                request=request,
                block_ids=tuple([] for _ in range(num_groups)),
                num_stored_blocks=[0] * num_groups,
            )

        if num_local_tokens := self._pending_local_hits.pop(req_id, None):
            # Eager CPU is inclusive: a GPU prefix hit also uses the CPU copy,
            # but eager stores skip it, so move it to the MRU end here.
            prefix_hit, _, _ = self.cpu_coordinator.find_longest_cache_hit(
                request.block_hashes, num_local_tokens
            )
            prefix_gids = [
                self.cpu_pools.gid_of_group(g, b.block_id)
                for g, grp in enumerate(prefix_hit)
                for b in grp
                if not b.is_null
            ]
            self.cpu_pools.touch(prefix_gids)
            self.cpu_pools.free(reversed(prefix_gids))

        # Pop the CPU hit cached by get_num_new_matched_tokens(). The
        # found blocks were pinned there to survive LRU eviction in the window
        # between get_num_new_matched_tokens() and this matching call.
        pending = self._pending_cpu_hits.pop(req_id, None)

        if num_external_tokens == 0:
            if pending is not None:
                logger.warning(
                    "SimpleCPUOffloadScheduler: update_state_after_alloc "
                    "called for req_id=%s with no external tokens but "
                    "get_num_new_matched_tokens() unexpectedly recorded "
                    "a pending CPU hit; releasing the stale pin.",
                    req_id,
                )
                self._t.release_hit(req_id)
            return

        if pending is None:
            logger.warning(
                "SimpleCPUOffloadScheduler: update_state_after_alloc called "
                "for req_id=%s with num_external_tokens=%d but no pending "
                "CPU hit from get_num_new_matched_tokens(); skipping load.",
                req_id,
                num_external_tokens,
            )
            return

        cpu_hit_blocks_full, _, num_computed_tokens = pending

        assert num_computed_tokens % self.block_size == 0, (
            "SimpleCPU external loads must start at a scheduler-block boundary"
        )
        # Fine-grained hits are hash-block aligned, not group-block aligned, so
        # the per-group block count below rounds up instead of dividing exactly.
        # Hash alignment is still required: it is what makes the accepted
        # external suffix start on a boundary every group can address.
        assert num_external_tokens % self.hash_block_size == 0, (
            f"num_external_tokens={num_external_tokens} is not aligned to "
            f"hash_block_size={self.hash_block_size}"
        )

        # The scheduler may have accepted fewer blocks than
        # get_num_new_matched_tokens() reported.
        # (e.g. due to token budget in test_partial_gpu_prefix_plus_cpu_load).
        # Cover T: need_pages, not full_pages. Fine-grained hits are
        # hash-aligned, so a partial last FA page still occupies a dest slot.
        # Hybrid T=32 / mamba 1568 → take 2 and 1, not 2 and 0.
        # FA must actually have those pages (silent [:cdiv] was dest[0] class).
        # Mamba may be short; null pads are structure (dest_map skips DMA).
        allow_short = [
            not issubclass(g.manager_cls, FullAttentionManager)
            for g in self.cpu_kv_cache_config.kv_cache_groups
        ]
        takes = clip_cover_hit_counts(
            num_external_tokens,
            self.group_block_sizes,
            [[blk.block_id for blk in cpu_hit_blocks_full[g]] for g in range(num_groups)],
            allow_short,
        )
        cpu_hit_blocks = []
        for g in range(num_groups):
            if g not in self.prefix_cacheable_group_ids:
                cpu_hit_blocks.append([])
                continue
            cpu_hit_blocks.append(list(cpu_hit_blocks_full[g][: takes[g]]))

        # First-fresh per group: dest[0:computed//page) is local GPU.
        # Never DMA into that prefix. Null (mamba/SWA pad) is skipped. One
        # pass per backing: pool ids become global ids (``tier_pools``).
        assert self.gpu_pools is not None
        gpu_block_ids: list[int] = []
        cpu_block_ids: list[int] = []
        for b in self._transfer_backings:
            hits_b = [
                cpu_hit_blocks[g] if self.cpu_pools.backing_of_group(g) == b else []
                for g in range(num_groups)
            ]
            if not any(hits_b):
                continue
            gpu_b, cpu_b, _ = map_external_hits_to_dest(
                num_computed_tokens,
                self.group_block_sizes,
                block_ids_by_group,
                hits_b,
            )
            gpu_block_ids.extend(self.gpu_pools.gid(b, i) for i in gpu_b)
            cpu_block_ids.extend(self.cpu_pools.gid(b, i) for i in cpu_b)

        # Pins both ends for the async load and drops the hit pin held since
        # get_num_new_matched_tokens().
        self._t.open_load(req_id, gpu_block_ids, cpu_block_ids)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> SimpleCPUOffloadMetadata:
        # --- Stores --- (this step's, then the finish-time ones staged since)
        t = self._t
        _, _, _, store_meta = self.prepare_store_specs(scheduler_output)
        store_event, store_gpu, store_cpu = t.dispatch_stores()
        finished_meta, self._finished_store_meta = self._finished_store_meta, []
        if store_event != NO_EVENT and store_meta is not None:
            store_meta.extend(finished_meta)
            assert len(store_meta) == len(store_gpu)
            self._store_meta[store_event] = store_meta

        snapshot_event, snapshot_gpu, snapshot_cpu = t.dispatch_snapshots()
        if snapshot_event != NO_EVENT:
            self._snapshot_keys[snapshot_event] = self._snapshot_staged_keys
            if self.enable_kv_cache_events:
                self._store_meta[snapshot_event] = self._snapshot_staged_meta
        self._snapshot_staged_keys, self._snapshot_staged_meta = [], []

        # --- Loads ---
        load_event, load_gpu, load_cpu, _ = t.dispatch_loads()

        result = SimpleCPUOffloadMetadata(
            load_event=load_event,
            load_gpu_blocks=load_gpu,
            load_cpu_blocks=load_cpu,
            load_event_to_reqs=dict(t.load_events()),
            store_event=store_event,
            store_gpu_blocks=store_gpu,
            store_cpu_blocks=store_cpu,
            snapshot_event=snapshot_event,
            snapshot_gpu_blocks=snapshot_gpu,
            snapshot_cpu_blocks=snapshot_cpu,
            need_flush=self._preempt_flush
            and bool(scheduler_output.preempted_req_ids),
        )
        return result

    def prepare_store_specs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        list[int],
        list[int],
        list[str],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        """Prepare store specs for the store event."""
        if self._lazy_mode:
            return self._prepare_lazy_store_specs()
        else:
            return self._prepare_eager_store_specs(scheduler_output)

    def _prepare_lazy_store_specs(
        self,
    ) -> tuple[
        list[int],
        list[int],
        list[str],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        """Offload cached GPU blocks near eviction.

        Walks the GPU free queue from its head, counting blocks that are
        free-or-offloaded (safe for the allocator to evict). Stops when
        target_free blocks are covered or CPU capacity is reached.
        """
        gpu_pool = self._gpu_block_pool
        if gpu_pool is None or self._target_free <= 0:
            return [], [], [], None

        free_queue = gpu_pool.free_block_queue
        cpu_pool = self.cpu_block_pool
        num_cpu_free = cpu_pool.get_num_free_blocks()

        gpu_ids: list[int] = []
        cands = []
        id_pool = gpu_pool._id_pool
        if id_pool is not None:
            # From the eviction head every time (upstream #65237): lazy stores
            # return there, so a cursor would skip or revisit them.
            walk_ids = id_pool.ids_after(-1, self._target_free)
            cands = [gpu_pool.blocks[i] for i in walk_ids]
        else:
            for covered, node in enumerate(free_queue.iter_blocks_after(None)):
                if covered >= self._target_free:
                    break
                cands.append(node)

        if cands:
            null_id = gpu_pool.null_block.block_id
            already = []
            for node in cands:
                bhash = node.block_hash
                already.append(
                    1
                    if bhash is not None
                    and cpu_pool.cached_block_hash_to_block.get_one_block(bhash)
                    is not None
                    else 0
                )
            gpu_ids, _ = admit_store(
                [n.block_id for n in cands],
                [1 if n.is_null else 0 for n in cands],
                [1 if n.block_hash is not None else 0 for n in cands],
                already,
                self._t.in_flight_ids(),
                null_id,
                num_cpu_free,
                target_cover=len(cands),
            )

        # Batch-allocate CPU blocks; staging pins the GPU sources.
        if gpu_ids:
            cpu_blocks = cpu_pool.get_new_blocks(len(gpu_ids))
            cpu_ids = [blk.block_id for blk in cpu_blocks]
            self._t.stage_store(gpu_ids, cpu_ids, False)
        else:
            cpu_ids = []

        return gpu_ids, cpu_ids, [], None

    def _prepare_eager_store_specs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        list[int],
        list[int],
        list[str],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        """Identify newly computed blocks to offload from scheduler requests.

        Only considers blocks whose KV data has been **confirmed computed** by
        the GPU. Blocks from the current step are stored on a later step, or by
        the finish-time flush if the request completes first.

        Returns:
            (gpu_block_ids, cpu_block_ids, req_ids, block_meta) for the store
            event. `block_meta` is None when kv cache events are disabled.

        """
        merged_gpu_block_ids: list[int] = []
        merged_cpu_block_ids: list[int] = []
        req_ids: list[str] = []
        merged_block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = (
            [] if self.enable_kv_cache_events else None
        )

        gpu_pools = self.gpu_pools
        if gpu_pools is None:
            return [], [], [], merged_block_meta
        cpu_pools = self.cpu_pools
        num_groups = len(self.cpu_kv_cache_config.kv_cache_groups)
        # Staging marks blocks in flight at once, so later candidates this
        # step dedup against them (X5).
        t = self._t
        num_free = {b: cpu_pools.num_free(b) for b in self._transfer_backings}

        block_state = scheduler_output.kv_connector_block_state
        boundary_offloads = (
            block_state.boundary_state_offloads if block_state is not None else {}
        )
        stats = self.boundary_store_stats
        preempted_req_ids = scheduler_output.preempted_req_ids or ()
        for req_id, entries in boundary_offloads.items():
            # The scheduler drains handoffs without filtering by request
            # liveness. A request that finished or was preempted in this step
            # is giving up its blocks, which may already have been reallocated
            # to another request; reading them would publish unrelated KV under
            # a valid hash. Drop conservatively, as the mooncake store does.
            if (
                req_id not in self._reqs_to_store
                or req_id in preempted_req_ids
                or req_id in scheduler_output.finished_req_ids
            ):
                stats.published += len(entries)
                stats.dropped_request_gone += len(entries)
                continue
            scheduled_for_req = False
            # ``boundary_tokens`` is not needed here: the cache key comes from
            # the handed-off block itself, not from the offered boundary.
            for group_id, pool_block_id, _ in entries:
                stats.published += 1
                backing = gpu_pools.backing_of_group(group_id)
                gpu_block_id = gpu_pools.gid(backing, pool_block_id)
                gpu_block = gpu_pools.block(gpu_block_id)
                admission = self._classify_store_candidate(gpu_block, gpu_block_id)
                if admission is _StoreAdmission.NULL_BLOCK:
                    stats.dropped_null_block += 1
                    continue
                if admission is _StoreAdmission.NOT_HASHED:
                    stats.dropped_not_hashed += 1
                    continue
                if admission is _StoreAdmission.IN_FLIGHT:
                    stats.skipped_in_flight += 1
                    continue
                if admission is _StoreAdmission.ALREADY_CACHED:
                    stats.skipped_already_cached += 1
                    continue
                if num_free[backing] <= 0:
                    stats.dropped_cpu_full += 1
                    logger.warning_once(
                        "SimpleCPU dropped a boundary-state handoff because "
                        "the CPU block pool is full; this boundary will not be retried."
                    )
                    continue
                cpu_block_id = cpu_pools.new_blocks(backing, 1)[0]
                merged_gpu_block_ids.append(gpu_block_id)
                merged_cpu_block_ids.append(cpu_block_id)
                if merged_block_meta is not None:
                    # Keep the metadata list index-parallel with the block ids.
                    # The hand-off block's own hashes are resolved at completion,
                    # so there is nothing to capture here; emit the event without
                    # a payload, as the size-mismatch fallback already does.
                    merged_block_meta.append({})
                t.stage_store([gpu_block_id], [cpu_block_id], False)
                num_free[backing] -= 1
                stats.stored += 1
                scheduled_for_req = True
            if scheduled_for_req:
                req_ids.append(req_id)

        # Preemption frees the request's blocks. It resumes with a full new
        # block table in its NewRequestData.
        for req_id in preempted_req_ids:
            state = self._reqs_to_store.get(req_id)
            if state is not None:
                state.block_ids = tuple([] for _ in range(num_groups))
                state.num_stored_blocks = [0] * num_groups

        for req_id, block_id_groups, is_full_table in yield_req_data(scheduler_output):
            state = self._reqs_to_store.get(req_id)
            if state is None:
                continue

            if is_full_table:
                state.block_ids = tuple([] for _ in range(num_groups))

            if block_id_groups:
                for g in range(min(num_groups, len(block_id_groups))):
                    if block_id_groups[g] is not None:
                        # Accumulate new block IDs.
                        state.block_ids[g].extend(block_id_groups[g])

            num_new_tokens = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            if num_new_tokens == 0:
                continue

            block_ids_by_group = state.block_ids
            if not block_ids_by_group:
                continue

            gpu_block_ids, advanced_per_group, block_meta = (
                self._select_eager_blocks_to_store(state, block_ids_by_group)
            )

            # Batch allocate the CPU destinations, each from its backing's
            # host pool, index-parallel with gpu_block_ids.
            cpu_block_ids = self._alloc_cpu_pairs(gpu_block_ids)
            for gid in gpu_block_ids:
                num_free[gpu_pools.backing_of(gid)] -= 1

            if cpu_block_ids:
                req_ids.append(req_id)
                merged_gpu_block_ids.extend(gpu_block_ids)
                merged_cpu_block_ids.extend(cpu_block_ids)
                t.stage_store(gpu_block_ids, cpu_block_ids, False)
                if merged_block_meta is not None:
                    assert block_meta is not None
                    merged_block_meta.extend(block_meta)

                logger.debug(
                    "Request %s: Scheduling store of %d blocks to CPU (%d groups)",
                    req_id,
                    len(cpu_block_ids),
                    num_groups,
                )

            # Advance per-group cursors (includes cached hits + newly stored)
            for g in range(num_groups):
                state.num_stored_blocks[g] += advanced_per_group[g]

        # A request can contribute both boundary and positional blocks to the
        # same event. Completion tracking is set-based, so keep one request ID.
        req_ids = list(dict.fromkeys(req_ids))
        return merged_gpu_block_ids, merged_cpu_block_ids, req_ids, merged_block_meta

    def _cached_gpu_block(
        self, resolved_hashes: "BlockHashList", block_idx: int, group_id: int
    ) -> "KVCacheBlock | None":
        """Return the GPU block still cached under this group's block hash."""
        if block_idx >= len(resolved_hashes):
            return None
        assert self.gpu_pools is not None
        blocks = self.gpu_pools.pool_of_group(group_id).get_cached_block(
            resolved_hashes[block_idx], [group_id]
        )
        return blocks[0] if blocks else None

    def _select_eager_blocks_to_store(
        self,
        state: StoreRequestState,
        block_ids_by_group: tuple[list[int], ...],
    ) -> tuple[
        list[int],
        list[int],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        """Return confirmed eager blocks (global ids), cursor advances, and
        event metadata."""
        gpu_pools = self.gpu_pools
        assert gpu_pools is not None
        gpu_block_ids: list[int] = []
        advanced_per_group = [0] * len(self.cpu_kv_cache_config.kv_cache_groups)
        block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = (
            [] if self.enable_kv_cache_events else None
        )
        request = state.request
        confirmed_tokens = request.num_computed_tokens - request.num_output_placeholders
        num_free = {b: self.cpu_pools.num_free(b) for b in self._transfer_backings}
        taken = dict.fromkeys(self._transfer_backings, 0)

        why = getattr(self, "_s5d_why", None)
        for g, group_gpu_ids in enumerate(block_ids_by_group):
            if g not in self.prefix_cacheable_group_ids:
                if why is not None:
                    why.append((g, "not_cacheable"))
                continue
            backing = gpu_pools.backing_of_group(g)
            if taken[backing] >= num_free[backing]:
                if why is not None:
                    why.append((g, "backing_full"))
                continue
            group_pool = gpu_pools.pool_of_group(g)
            group_manager = self.cpu_coordinator.single_type_managers[g]
            if not group_manager.has_positionally_stable_blocks:
                if why is not None:
                    why.append((g, "unstable"))
                continue
            # FIXME (yifan): handle CPU cache eviction, where
            # num_stored_blocks can be stale and omit evicted blocks in
            # the middle of the request.
            group_size = self.group_block_sizes[g]
            # STORE ready is prefix (full_pages), not cover. A partial last
            # page is not hash-complete and must not be offloaded. The group's
            # cacheable prefix mimics the GPU manager: it rounds to the
            # granularity a lookup can land on and handles EAGLE's extra block
            # and unfinalized tokens (vLLM #60071), which our own alignment
            # here duplicated.
            cacheable_tokens = self.cpu_coordinator.get_num_cacheable_tokens(
                confirmed_tokens, g
            )
            cacheable_tokens = min(
                cacheable_tokens, len(request.block_hashes) * self.hash_block_size
            )
            ready = min(len(group_gpu_ids), full_pages(cacheable_tokens, group_size))
            resolved_hashes = resolve_block_hashes(
                request.block_hashes, self.hash_block_size, group_size
            )
            curr_mm_idx = 0
            secondary_mm_idx = 0
            start = state.num_stored_blocks[g]
            n_gpu = len(group_pool.blocks)
            if why is not None:
                why.append((g, "scan", f"ids={list(group_gpu_ids)[:6]}", f"start={start}",
                            f"ready={ready}", f"cacheable={cacheable_tokens}", f"gsize={group_size}"))
            for i, gpu_block_id in enumerate(group_gpu_ids[start:ready], start=start):
                # Independent slabs / dummy idx=-1 are not indexes into the
                # FA BlockPool. Abort used to IndexError here and kill EngineCore.
                if (
                    gpu_block_id is None
                    or int(gpu_block_id) < 0
                    or int(gpu_block_id) >= n_gpu
                ):
                    recovered = self._cached_gpu_block(resolved_hashes, i, g)
                    if recovered is None:
                        advanced_per_group[g] += 1
                        continue
                    gpu_block = recovered
                    gpu_block_id = gpu_block.block_id
                    if (
                        gpu_block_id is None
                        or int(gpu_block_id) < 0
                        or int(gpu_block_id) >= n_gpu
                    ):
                        advanced_per_group[g] += 1
                        continue
                gpu_block = group_pool.blocks[int(gpu_block_id)]
                if gpu_block.is_null:
                    # Sliding-window groups null pages that left the window
                    # before the connector sees the block table, but the
                    # retained prefix-cache tail stays hashed in the GPU free
                    # queue; store it from there.
                    recovered = self._cached_gpu_block(resolved_hashes, i, g)
                    if recovered is None:
                        advanced_per_group[g] += 1
                        continue
                    gpu_block = recovered
                    gpu_block_id = gpu_block.block_id
                gid = gpu_pools.gid(backing, int(gpu_block_id))
                adm = self._classify_store_candidate(gpu_block, gid)
                if why is not None:
                    why.append((g, i, int(gpu_block_id), str(adm),
                                gpu_block.block_hash is not None, gpu_block.is_null))
                if adm is not _StoreAdmission.READY:
                    advanced_per_group[g] += 1
                    continue
                if taken[backing] >= num_free[backing]:
                    break
                primary_block_hash = gpu_block.block_hash
                assert primary_block_hash is not None
                gpu_block_ids.append(gid)
                taken[backing] += 1
                advanced_per_group[g] += 1
                if block_meta is not None:
                    token_start = i * group_size
                    token_end = token_start + group_size
                    parent_hash = (
                        None
                        if i == 0
                        else maybe_convert_block_hash(resolved_hashes[i - 1])
                    )
                    lora_req = request.lora_request
                    extra_keys, curr_mm_idx = (
                        self.cpu_block_pool.generate_event_extra_keys(
                            request, token_start, token_end, curr_mm_idx
                        )
                    )
                    meta_by_hash = {
                        primary_block_hash: BlockStoreMeta(
                            token_ids=list(
                                request.all_token_ids[token_start:token_end]
                            ),
                            parent_block_hash=parent_hash,
                            lora_id=lora_req.adapter_id if lora_req else None,
                            lora_name=lora_req.name if lora_req else None,
                            extra_keys=extra_keys,
                            lookahead_token_ids=(
                                self.cpu_block_pool.get_lookahead_token_ids(
                                    request, token_end
                                )
                                if self.cpu_block_pool.num_hash_lookahead_tokens
                                else None
                            ),
                        )
                    }
                    first_hash_idx = token_start // self.hash_block_size
                    last_hash_idx = token_end // self.hash_block_size
                    for hash_idx in range(first_hash_idx, last_hash_idx):
                        block_hash = make_block_hash_with_group_id(
                            request.block_hashes[hash_idx], g
                        )
                        if block_hash is None or block_hash == primary_block_hash:
                            continue
                        hash_start = hash_idx * self.hash_block_size
                        hash_end = hash_start + self.hash_block_size
                        secondary_extra_keys, secondary_mm_idx = (
                            self.cpu_block_pool.generate_event_extra_keys(
                                request,
                                hash_start,
                                hash_end,
                                secondary_mm_idx,
                            )
                        )
                        meta_by_hash[block_hash] = BlockStoreMeta(
                            token_ids=request.all_token_ids[hash_start:hash_end],
                            parent_block_hash=(
                                None
                                if hash_idx == 0
                                else maybe_convert_block_hash(
                                    request.block_hashes[hash_idx - 1]
                                )
                            ),
                            lora_id=lora_req.adapter_id if lora_req else None,
                            lora_name=lora_req.name if lora_req else None,
                            extra_keys=secondary_extra_keys,
                            block_size=self.hash_block_size,
                            lookahead_token_ids=(
                                self.cpu_block_pool.get_lookahead_token_ids(
                                    request, hash_end
                                )
                                if self.cpu_block_pool.num_hash_lookahead_tokens
                                else None
                            ),
                        )
                    block_meta.append(meta_by_hash)

        return gpu_block_ids, advanced_per_group, block_meta

    def _classify_store_candidate(
        self, gpu_block: "KVCacheBlock", gpu_gid: int
    ) -> _StoreAdmission:
        """``gpu_gid``: the block's global id (in-flight ids are global)."""
        bhash = gpu_block.block_hash
        already = (
            bhash is not None
            and self.cpu_pools.pool_of_group(get_group_id(bhash))
            .cached_block_hash_to_block.get_one_block(bhash)
            is not None
        )
        assert self.gpu_pools is not None
        backing = self.gpu_pools.backing_of(gpu_gid)
        null_id = self.gpu_pools.gid(
            backing, self.gpu_pools.pools[backing].null_block.block_id
        )
        _, why = admit_store(
            [gpu_gid],
            [1 if gpu_block.is_null else 0],
            [1 if bhash is not None else 0],
            [1 if already else 0],
            [gpu_gid] if self._t.in_flight(gpu_gid) else [],
            null_id,
            max_take=1,
            target_cover=0,
        )
        return {
            ADMIT_READY: _StoreAdmission.READY,
            ADMIT_NULL: _StoreAdmission.NULL_BLOCK,
            ADMIT_NOT_HASHED: _StoreAdmission.NOT_HASHED,
            ADMIT_IN_FLIGHT: _StoreAdmission.IN_FLIGHT,
            ADMIT_ALREADY: _StoreAdmission.ALREADY_CACHED,
        }[why[0]]

    def _alloc_cpu_pairs(self, gpu_gids: list[int]) -> list[int]:
        """Host destinations for GPU blocks, each from its own backing's host
        pool; index-parallel with ``gpu_gids``."""
        if not gpu_gids:
            return []
        assert self.gpu_pools is not None
        backings = [self.gpu_pools.backing_of(g) for g in gpu_gids]
        fresh = {
            b: iter(self.cpu_pools.new_blocks(b, backings.count(b)))
            for b in dict.fromkeys(backings)
        }
        return [next(fresh[b]) for b in backings]

    def get_boundary_store_stats(self) -> BoundaryStoreStats:
        return replace(self.boundary_store_stats)

    def get_stats(self) -> SimpleCPUOffloadStats:
        """Drain per-step stats for the connector's stats hooks."""
        stats = SimpleCPUOffloadStats()

        current = self.boundary_store_stats
        for outcome, field_name in OUTCOME_TO_FIELD.items():
            delta = getattr(current, field_name) - getattr(
                self._boundary_stats_snapshot, field_name
            )
            if delta > 0:
                stats.increase_counter(MetricName.SAVE_OUTCOMES, delta, (outcome,))
        self._boundary_stats_snapshot = replace(current)

        if self._interval_load_blocks_completed:
            stats.increase_counter(
                MetricName.LOAD_BLOCKS,
                self._interval_load_blocks_completed,
            )
            self._interval_load_blocks_completed = 0

        stats.set_gauge(
            MetricName.USED_BLOCKS,
            self.num_cpu_blocks - self.cpu_block_pool.get_num_free_blocks(),
        )
        # Store bookkeeping lives in the transfer table (C++ core, S5c).
        stats.set_gauge(
            MetricName.PENDING_STORE_BLOCKS, self._t.pending_store_blocks()
        )
        stats.set_gauge(MetricName.INFO, 1, self._info_labelvalues)
        return stats

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Handle async transfer completions from worker.

        Load completions arrive via finished_recving (real req_ids).
        Store completions arrive via kv_connector_worker_meta as
        per-event worker counts; the table sums them across steps and hands
        back an event once all workers have reported it.
        """
        t = self._t
        # --- Load completions ---
        for req_id in list(connector_output.finished_recving or []):
            completed_blocks = t.load_done(req_id)
            if completed_blocks:
                self._interval_load_blocks_completed += completed_blocks

        # --- Store completions ---
        meta = connector_output.kv_connector_worker_meta
        if isinstance(meta, SimpleCPUOffloadWorkerMetadata):
            for event_idx in t.report_stores(list(meta.completed_store_events.items())):
                gpu_ids, cpu_ids = t.store_pairs(event_idx)
                self._register_stored_copies(
                    gpu_ids,
                    cpu_ids,
                    self._store_meta.pop(event_idx, None),
                    keys=self._snapshot_keys.pop(event_idx, None),
                )
                t.release_store(event_idx)
                if self._preempt_pins:
                    self._preempt_pins.difference_update(gpu_ids)
                logger.debug(
                    "Store event %d completed: cached %d blocks to CPU",
                    event_idx,
                    len(cpu_ids),
                )

        # Store refs are released above, so the scheduler's free of these
        # requests is the last one and decides their LRU order (T15).
        if ready := t.take_ready():
            if connector_output.finished_sending is None:
                connector_output.finished_sending = set()
            connector_output.finished_sending |= set(ready)

    def _register_stored_copies(
        self,
        gpu_block_ids: list[int],
        cpu_block_ids: list[int],
        block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = None,
        keys: list[_BlockKeys] | None = None,
    ) -> None:
        """Register copied blocks in the CPU prefix cache (and emit their KV
        events). The transfer table releases the pins afterwards. ``keys``:
        the GPU blocks' keys captured when the copy was staged (a sync
        preemption snapshot's GPU block may have been re-keyed since)."""
        assert len(cpu_block_ids) == len(gpu_block_ids)
        assert block_meta is None or len(block_meta) == len(gpu_block_ids)

        gpu_pools = self.gpu_pools
        assert gpu_pools is not None
        for i, (gpu_block_id, cpu_block_id) in enumerate(
            zip(gpu_block_ids, cpu_block_ids)
        ):
            gpu_backing, gpu_local = gpu_pools.locate(gpu_block_id)
            gpu_pool = gpu_pools.pools[gpu_backing]
            gpu_block = gpu_pool.blocks[gpu_local]
            cpu_backing, cpu_local = self.cpu_pools.locate(cpu_block_id)
            assert cpu_backing == gpu_backing, "transfer pair crosses backings"
            cpu_pool = self.cpu_pools.pools[cpu_backing]
            cpu_block = cpu_pool.blocks[cpu_local]
            if keys is None:
                primary_hash = gpu_block.block_hash
                primary_tokens = gpu_block.block_hash_num_tokens
                secondary_hashes = gpu_pool.cached_block_hashes_by_block.get(
                    gpu_local, ()
                )
            else:
                primary_hash, primary_tokens, secondary_hashes = keys[i]
            assert primary_hash is not None
            if _S5D_DEBUG and keys is not None:
                logger.warning(
                    "TETNIC_S5D_REGISTER gpu=%d cpu=%d backing=%d group=%d "
                    "tokens=%s secondary=%d hash=%s gpu_now=%s",
                    gpu_block_id, cpu_block_id, cpu_backing,
                    get_group_id(primary_hash), primary_tokens,
                    len(secondary_hashes), get_block_hash(primary_hash).hex()[:16],
                    None if gpu_block.block_hash is None
                    else get_block_hash(gpu_block.block_hash).hex()[:16],
                )
            cpu_pool._insert_block_hash(
                primary_hash,
                cpu_block,
                num_tokens=primary_tokens,
            )
            for block_hash in secondary_hashes:
                cpu_pool._insert_block_hash(block_hash, cpu_block, num_tokens=None)
            if self.enable_kv_cache_events:
                meta_by_hash = block_meta[i] if block_meta is not None else {}
                primary_group_idx = get_group_id(primary_hash)
                primary_block_size = self.group_block_sizes[primary_group_idx]
                events_to_emit: list[
                    tuple[BlockHashWithGroupId, BlockStoreMeta | None, int]
                ] = [
                    (
                        primary_hash,
                        meta_by_hash.get(primary_hash),
                        primary_block_size,
                    )
                ]
                for secondary_hash in secondary_hashes:
                    secondary_meta = meta_by_hash.get(secondary_hash)
                    events_to_emit.append(
                        (
                            secondary_hash,
                            secondary_meta,
                            secondary_meta.block_size
                            if secondary_meta is not None
                            and secondary_meta.block_size is not None
                            else 0,
                        )
                    )

                for block_hash, meta, event_block_size in events_to_emit:
                    group_idx = get_group_id(block_hash)
                    group = self.cpu_kv_cache_config.kv_cache_groups[group_idx]
                    if meta is not None and len(meta.token_ids) != event_block_size:
                        # token_ids were sliced with a different g_block_size
                        # (e.g. Mamba+DCP where capture uses spec.block_size *
                        # cp_world_size but the event emits spec.block_size * 1).
                        # Emit empty metadata until #49962 fixes the sizing.
                        token_ids = []
                        parent_block_hash = None
                        extra_keys = None
                    else:
                        token_ids = meta.token_ids if meta else []
                        parent_block_hash = meta.parent_block_hash if meta else None
                        extra_keys = meta.extra_keys if meta else None
                    cpu_pool.kv_event_queue.append(
                        BlockStored(
                            block_hashes=[
                                maybe_convert_block_hash(get_block_hash(block_hash))
                            ],
                            parent_block_hash=parent_block_hash,
                            token_ids=token_ids,
                            block_size=event_block_size,
                            lora_id=meta.lora_id if meta else None,
                            medium=self.kv_event_medium,
                            lora_name=meta.lora_name if meta else None,
                            extra_keys=to_event_extra_keys(extra_keys and [extra_keys]),
                            group_idx=group_idx,
                            kv_cache_spec_kind=get_kv_cache_kind(
                                group.manager_config, group.kv_cache_specs.values()
                            ).value,
                            kv_cache_spec_sliding_window=getattr(
                                group.manager_config.params, "sliding_window", None
                            ),
                            locality="LOCAL",
                            lookahead_token_ids=(
                                [meta.lookahead_token_ids]
                                if token_ids
                                and meta is not None
                                and meta.lookahead_token_ids is not None
                                else None
                            ),
                        )
                    )


    def has_pending_stores(self) -> bool:
        """Return True if a store transfer is queued or in flight, or a held
        request still has to be handed back to the scheduler."""
        return self._t.has_pending_stores()

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Always returns (False, None). GPU blocks are protected by ref_cnt,
        so the scheduler can free blocks immediately."""
        self._pending_local_hits.pop(request.request_id, None)
        self._finish(request.request_id, [])
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Hold the scheduler's free while any of the request's stored-group
        blocks is still being copied to host. Releasing a store pin re-queues
        a block at the MRU end, so freeing around the pins would put the
        prompt head (stored early) ahead of its tail in the LRU queue and
        evict it first; holding and freeing once, via the coordinator's
        tail-first chain, keeps the head last (T15)."""
        self._queue_finished_eager_store(request, block_ids)
        assert self.gpu_pools is not None
        # Scheduler block ids are pool ids; the table's are global ids.
        gids = [
            self.gpu_pools.gid_of_group(g, bid)
            for g in self.prefix_cacheable_group_ids
            if g < len(block_ids)
            for bid in block_ids[g]
            if bid is not None and bid >= 0
        ]
        return self._finish(request.request_id, gids), None

    def _finish(self, req_id: str, held_candidates: list[int]) -> bool:
        """Drop the request's hit pin and its undispatched load (a dispatched
        load is released on completion), forget its store cursors, and hold
        it if a candidate block is in flight."""
        self._pending_cpu_hits.pop(req_id, None)
        self._reqs_to_store.pop(req_id, None)
        return self._t.finish(req_id, held_candidates)

    def _queue_finished_eager_store(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> None:
        """Queue confirmed eager blocks omitted after a request enters decode."""
        state = self._reqs_to_store.get(request.request_id)
        gpu_pools = self.gpu_pools
        if state is None or gpu_pools is None:
            return
        gpu_ids, _, block_meta = self._select_eager_blocks_to_store(state, block_ids)
        # Host capacity is per backing: _alloc_cpu_pairs takes each block from
        # the host pool of its own backing, so one pool free count is neither
        # the limit nor the budget (two backings, e.g. INT8 KV with sliding
        # window layers skipped on host).
        budget = {b: self.cpu_pools.num_free(b) for b in self._transfer_backings}
        for gid in set(gpu_ids):
            budget[gpu_pools.backing_of(gid)] -= 1
        # Decode tokens can fill a boundary block already selected by the
        # positional scan above; pass `set(gpu_ids)` so we never allocate two
        # CPU blocks for one GPU block.
        sources = self._find_finish_store_sources(state, block_ids, set(gpu_ids))
        for gpu_block_id in sources:
            backing = gpu_pools.backing_of(gpu_block_id)
            if budget.get(backing, 0) <= 0:
                continue
            budget[backing] -= 1
            gpu_ids.append(gpu_block_id)
            if block_meta is not None:
                # The block's own hashes are registered at completion, so no
                # capture is needed here; emit the event without a payload, as
                # the size-mismatch fallback above already does.
                block_meta.append({})
        if not gpu_ids:
            return
        cpu_ids = self._alloc_cpu_pairs(gpu_ids)
        self._t.stage_store(gpu_ids, cpu_ids, True)
        if block_meta is not None:
            self._finished_store_meta.extend(block_meta)

    def request_preempted(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        state_offloads: list[tuple[int, int, int]],
    ) -> None:
        """Copy what a preempted request needs to resume where it stopped
        (design S5d): its confirmed pages not yet on host (eager stores lag a
        step, and the preemption resets the request's store cursor) and the
        Mamba states it resumes from. Called before the scheduler frees the
        blocks. ``async`` pins the GPU blocks until the store completes;
        ``has_preempt_snapshot_pins`` then tells the scheduler to wait for
        them rather than preempt another request."""
        state = self._reqs_to_store.get(request.request_id)
        if state is None:
            return
        if self._preempt_snapshot != "off" and self.gpu_pools is not None:
            self._stage_preempt_snapshot(state, block_ids, state_offloads)
        # The resume sends the whole block table again, and under the V2 model
        # runner as a new request (no resumed flag for the reset below in
        # _prepare_eager_store_specs): start this request's cursors over here.
        num_groups = len(self.cpu_kv_cache_config.kv_cache_groups)
        state.block_ids = tuple([] for _ in range(num_groups))
        state.num_stored_blocks = [0] * num_groups

    def _stage_preempt_snapshot(
        self,
        state: StoreRequestState,
        block_ids: tuple[list[int], ...],
        state_offloads: list[tuple[int, int, int]],
    ) -> None:
        gpu_pools = self.gpu_pools
        assert gpu_pools is not None
        if _S5D_DEBUG:
            self._s5d_why = []
        try:
            gpu_ids, _, block_meta = self._select_eager_blocks_to_store(state, block_ids)
        finally:
            why, self._s5d_why = getattr(self, "_s5d_why", None), None
        if why is not None:
            logger.warning(
                "TETNIC_S5D_SELECT %s computed=%d stored=%s nblocks=%s why=%s",
                state.request.request_id, state.request.num_computed_tokens,
                list(state.num_stored_blocks), [len(b) for b in block_ids], why,
            )
        num_free = {b: self.cpu_pools.num_free(b) for b in self._transfer_backings}
        for gid in gpu_ids:
            num_free[gpu_pools.backing_of(gid)] -= 1
        for group_id, pool_block_id, _ in state_offloads:
            if group_id not in self.prefix_cacheable_group_ids:
                continue
            backing = gpu_pools.backing_of_group(group_id)
            if backing not in num_free or num_free[backing] <= 0:
                continue
            gid = gpu_pools.gid(backing, pool_block_id)
            if gid in gpu_ids or (
                self._classify_store_candidate(gpu_pools.block(gid), gid)
                is not _StoreAdmission.READY
            ):
                continue
            gpu_ids.append(gid)
            num_free[backing] -= 1
            if block_meta is not None:
                # Registered from the block's own hashes at completion.
                block_meta.append({})
        if _S5D_DEBUG:
            logger.warning(
                "TETNIC_S5D_STAGE %s computed=%d gpu_ids=%s backings=%s "
                "state_offloads=%s free=%s",
                state.request.request_id, state.request.num_computed_tokens,
                gpu_ids, [gpu_pools.backing_of(g) for g in gpu_ids],
                state_offloads, num_free,
            )
            logger.warning(
                "TETNIC_S5D_STAGE_KEYS %s req_hashes=%s gpu_hashes=%s",
                state.request.request_id,
                [bytes(h).hex()[:16] for h in state.request.block_hashes[:3]],
                [
                    (gpu_pools.block(g).block_hash is not None)
                    and (get_group_id(gpu_pools.block(g).block_hash),
                         get_block_hash(gpu_pools.block(g).block_hash).hex()[:16],
                         gpu_pools.block(g).block_hash_num_tokens)
                    for g in gpu_ids
                ],
            )
        if not gpu_ids:
            return
        cpu_ids = self._alloc_cpu_pairs(gpu_ids)
        self.preempt_snapshot_blocks += len(gpu_ids)
        if self._preempt_snapshot == "sync":
            # Copied before the step touches any block; the GPU blocks are
            # free at once, so their keys are taken now.
            for gid in gpu_ids:
                backing, local = gpu_pools.locate(gid)
                pool = gpu_pools.pools[backing]
                block = pool.blocks[local]
                self._snapshot_staged_keys.append(
                    (
                        block.block_hash,
                        block.block_hash_num_tokens,
                        tuple(pool.cached_block_hashes_by_block.get(local, ())),
                    )
                )
            if block_meta is not None:
                self._snapshot_staged_meta.extend(block_meta)
            self._t.stage_snapshot(gpu_ids, cpu_ids)
            return
        self._t.stage_store(gpu_ids, cpu_ids, True)
        if block_meta is not None:
            self._finished_store_meta.extend(block_meta)
        self._preempt_pins.update(gpu_ids)

    @property
    def preempt_snapshot_enabled(self) -> bool:
        return self._preempt_snapshot != "off"

    def has_preempt_snapshot_pins(self) -> bool:
        """A preempted request's blocks are pinned for a snapshot store that
        has not completed: they return to the pool when it does."""
        return bool(self._preempt_pins)

    def _find_finish_store_sources(
        self,
        state: StoreRequestState,
        block_ids: tuple[list[int], ...],
        seen: set[int],
    ) -> Iterator[int]:
        """Find retained checkpoints and prompt tails missing from CPU.

        For positionally stable attention groups, mirrors
        `FullAttentionManager._cache_partial_tail_block`: attention block
        tables are append-only, so the final prompt hash boundary is located
        positionally (`tail_idx`), and boundaries on a physical block edge are
        already covered by the positional scan. Behind the eager cursor, only
        revisit that prompt tail so ordinary CPU LRU evictions stand.

        Checks every cacheable non-host-resident group, including replicated
        draft attention groups under DCP. Groups that never key a prompt tail
        are filtered by the registered-key check below. Prefix-cached Mamba
        tables are not positional, so they are scanned from index 0 by their
        registered keys (including decode checkpoints published by
        `cache_retained_blocks`).

        Only block IDs are yielded: store completion replays each GPU block's
        registered primary and alias hashes onto the CPU block, so no keys need
        to be captured here.
        """
        gpu_pool = self._gpu_block_pool
        assert gpu_pool is not None
        cpu_hashes = self.cpu_block_pool.cached_block_hash_to_block
        request = state.request
        prompt_tail_tokens = min(
            get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.cpu_block_pool.num_hash_lookahead_tokens,
                alignment_tokens=self.hash_block_size,
            ),
            len(request.block_hashes) * self.hash_block_size,
        )
        for group_idx in self.prefix_cacheable_group_ids:
            if self.cpu_kv_cache_config.kv_cache_groups[group_idx].host_resident:
                continue
            manager = self.cpu_coordinator.single_type_managers[group_idx]
            start = (
                state.num_stored_blocks[group_idx]
                if manager.has_positionally_stable_blocks
                else 0
            )
            group_ids = block_ids[group_idx]
            tail_idx, tail_offset = divmod(
                prompt_tail_tokens, self.group_block_sizes[group_idx]
            )
            indices: Iterable[int] = range(start, len(group_ids))
            if tail_offset and tail_idx < min(start, len(group_ids)):
                indices = chain((tail_idx,), indices)
            for idx in indices:
                gpu_block_id = group_ids[idx]
                # Scheduler block ids are pool-local; the table and `seen`
                # carry global ids (identical for a single backing).
                gid = (
                    self.gpu_pools.gid_of_group(group_idx, gpu_block_id)
                    if self.gpu_pools is not None
                    else gpu_block_id
                )
                if gid in seen or self._t.in_flight(gid):
                    continue
                gpu_block = gpu_pool.blocks[gpu_block_id]
                primary = gpu_block.block_hash
                if primary is None:
                    continue
                primary_missing = (
                    idx >= start and cpu_hashes.get_one_block(primary) is None
                )
                alias_missing = any(
                    cpu_hashes.get_one_block(alias) is None
                    for alias in gpu_pool.cached_block_hashes_by_block.get(
                        gpu_block_id, ()
                    )
                )
                if primary_missing or alias_missing:
                    seen.add(gid)
                    yield gid

    def _free_pending_cpu_hit(
        self, pending: tuple[tuple[list["KVCacheBlock"], ...], int, int]
    ) -> None:
        """Release the temporary CPU block pin taken in get_num_new_matched_tokens()."""
        cpu_hit_blocks, _hit_length, _num_computed_tokens = pending
        blocks_to_free = [
            blk for grp in cpu_hit_blocks for blk in grp if not blk.is_null
        ]
        if blocks_to_free:
            self.cpu_block_pool.free_blocks(reversed(blocks_to_free))  # tail first

    def _cleanup_load_request(self, req_id: str) -> int:
        """Release all load resources for a request.

        Shared between request_finished() and update_connector_output() paths.
        Removes the request from _reqs_to_load, cleans up event mappings,
        and frees CPU/GPU touch refs.

        Returns the number of blocks in the load if it had been issued to
        the worker, else 0 (never-issued loads are not counted as completed
        by the caller).
        """
        state = self._reqs_to_load.pop(req_id, None)
        if state is None:
            state = self._abandoned_reqs_to_load.pop(req_id, None)
        if state is None:
            return 0
        # Remove from load event mapping (only this req, not whole event)
        if state.load_event is not None:
            reqs = self._load_event_to_reqs.get(state.load_event)
            if reqs is not None:
                with contextlib.suppress(ValueError):
                    reqs.remove(req_id)
                if not reqs:
                    self._load_event_to_reqs.pop(state.load_event, None)

        if state.transfer_meta is not None:
            # Free CPU touch refs, tail first
            self.cpu_block_pool.free_blocks(
                self.cpu_block_pool.blocks[bid]
                for bid in reversed(state.transfer_meta.cpu_block_ids)
            )
            # Free GPU touch refs
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.free_blocks(
                self._gpu_block_pool.blocks[bid]
                for bid in state.transfer_meta.gpu_block_ids
            )

        if state.load_event is None:
            return 0
        return len(state.transfer_meta.gpu_block_ids)

    def _requeue_cpu_prefix(
        self, request: "Request", max_length: int | None = None
    ) -> None:
        """Requeue the CPU prefix a lookup of `request` would hit as most recent.

        Stores land in prefix order and an admission-time requeue ages while
        the request runs, but a lookup stops at the first missing block. Requeue
        the hit tail first, as the GPU KV cache manager frees blocks, so the
        eviction takes the end of a prefix before its start.
        """
        if max_length is None:
            max_length = len(request.block_hashes) * self.hash_block_size
        hit, _, _ = self.cpu_coordinator.find_longest_cache_hit(
            request.block_hashes, max_length
        )
        blocks = [blk for grp in hit for blk in grp if not blk.is_null]
        self.cpu_block_pool.touch(blocks)
        self.cpu_block_pool.free_blocks(reversed(blocks))

    def _cleanup_store_request(self, req_id: str) -> None:
        """Release store metadata for a request.

        Metadata-only cleanup but no block freeing; block caching and GPU ref
        releasing happen in update_connector_output().
        """
        state = self._reqs_to_store.pop(req_id, None)
        if state is None:
            return
        for event_idx in list(state.store_events):
            if (reqs := self._store_event_to_reqs.get(event_idx)) is not None:
                with contextlib.suppress(ValueError):
                    reqs.remove(req_id)
                if not reqs:
                    self._store_event_to_reqs.pop(event_idx, None)
        state.store_events.clear()

    def take_events(self) -> Iterable[KVCacheEvent]:
        events = [
            e for b in self.cpu_pools.backings for e in self.cpu_pools.pools[b].take_events()
        ]
        for event in events:
            if isinstance(event, BlockRemoved):
                event.medium = self.kv_event_medium
                event.locality = "LOCAL"
        return events

    def reset(self) -> bool:
        """Abandon pending transfers and reset the CPU cache when safe.

        Worker-side DMA may still be using blocks after reset is requested.
        The table keeps those pins until the existing completion path reports
        the transfer finished, then releases them without caching abandoned
        store results.
        """
        # Pending-hit pins are table-held; drop them (and the metadata) so a
        # reset cannot leave a stale pending hit behind.
        for pending_req_id in list(self._pending_cpu_hits):
            self._t.release_hit(pending_req_id)
        self._pending_cpu_hits.clear()
        idle = self._t.reset()
        self._pending_local_hits.clear()
        self._preempt_pins.clear()
        self._snapshot_staged_keys, self._snapshot_staged_meta = [], []
        self._snapshot_keys.clear()
        self._store_meta.clear()
        self._finished_store_meta = []
        self._reqs_to_store.clear()
        # Seed the fresh counters with outcomes since the last drain so a
        # mid-interval reset() does not drop them from the next report.
        undrained = BoundaryStoreStats(
            **{
                f.name: max(
                    0,
                    getattr(self.boundary_store_stats, f.name)
                    - getattr(self._boundary_stats_snapshot, f.name),
                )
                for f in fields(BoundaryStoreStats)
            }
        )
        self.boundary_store_stats = undrained
        self._boundary_stats_snapshot = BoundaryStoreStats()
        # Event indexes stay monotonic in the table, ahead of the workers'
        # high-water marks, so they never collide.
        if not idle:
            return False

        # Every host pool, even when one refuses (it logs why).
        return all([p.reset_prefix_cache() for p in self.cpu_pools.pools.values()])

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_core_pool import CoreBlockPool, kv_core_enabled
from vllm.v1.core.kv_cache_pages import (
    can_allocate_pages,
    eagle_drop_mamba_checkpoint,
    eagle_group_ids_fallback,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    eagle_proof_margin,
    partial_hash_hits_enabled,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
    create_single_type_manager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    prefix_lookup_groups,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_core_tables import CoreTables

logger = init_logger(__name__)


def _validate_prefix_cache_retention_interval(
    retention_interval: int | None,
    scheduler_block_size: int,
    kv_cache_config: KVCacheConfig,
) -> None:
    if retention_interval is None:
        return

    # Retention sparsifies sliding-window and Mamba (linear-attention)
    # checkpoints; full-attention and chunked-local groups cache densely and
    # ignore it (their hit granularity must stay fine).
    #
    # Positive intervals on Mamba are a production feature of the tetnic line
    # (the live V100 engine runs --prefix-cache-retention-interval 1648 with
    # Mamba groups in align mode) and MambaManager.reachable_block_mask
    # implements them (one state per interval-sized segment). The 1219 merge
    # temporarily replaced this with upstream's None/0-only rule, which made
    # the validator contradict the mask; restored to the live form.
    if not any(
        issubclass(g.manager_cls, (SlidingWindowManager, MambaManager))
        for g in kv_cache_config.kv_cache_groups
    ):
        if retention_interval == 0:
            return
        raise ValueError(
            "prefix_cache_retention_interval is set but this model has "
            "no sliding-window or Mamba KV cache group, so retention has no "
            "effect. Set it to 0 (it only applies to sliding-window and Mamba "
            "attention)."
        )

    if retention_interval < 0 or retention_interval % scheduler_block_size != 0:
        raise ValueError(
            f"prefix_cache_retention_interval ({retention_interval}) "
            "must be non-negative and a multiple of scheduler_block_size "
            f"({scheduler_block_size})."
        )


def external_resume_boundary(
    num_prompt_tokens: int, reprefill_tokens: int, scheduler_block_size: int
) -> int:
    """Where an external hit on this prompt ends, or 0 if there is none.

    A connector that cannot restore every prefix-cacheable group caps its hits
    ``reprefill_tokens`` short of the end (see
    ``KVConnectorBase_V1.external_hit_reprefill_tokens``). A recurrent state
    kept only at the last replay boundary sits past that cap, so the capped hit
    could never resume. Keeping a state at the capped, block-aligned position
    lets an identical resend, or any follow-up shorter than the tail, resume
    from the external tier. The scheduler ends a prefill chunk there so the
    state exists; the coordinator adds it to the replay boundaries so it is
    hashed (and handed to the connector).
    """
    if reprefill_tokens <= 0:
        return 0
    block = scheduler_block_size
    return max((num_prompt_tokens - 1 - reprefill_tokens) // block * block, 0)


def replay_boundaries(
    num_prompt_tokens: int,
    scheduler_block_size: int | None = None,
    use_eagle: bool = False,
    *,
    num_hash_lookahead_tokens: int,
) -> tuple[int, ...]:
    """Positions a later request replaying a prompt can resume at.

    A hit is the shortest across all groups, so every group retains state
    at each position; EAGLE groups also keep the block above, which they
    match and drop back from (see `reachable_block_mask`).

    Two positions are reachable: a resend of the identical prompt is capped
    at `num_tokens - 1` (its last token is recomputed for logits), a
    longer sibling matches the final aligned block. They differ only on a
    block-aligned prompt, where retaining just the higher one collapses the
    resend's hit to 0. The alignment is the scheduler block size, not the
    finer hash granularity, which would over-estimate the reach.

    A lookahead hash exists only once the tokens after its block are known, so
    a resend reaches at most `num_tokens - num_hash_lookahead_tokens`.
    """
    if scheduler_block_size is None:
        # Upstream's signature (12-08 merge): the offloading / umbp /
        # mooncake_store connectors call replay_boundaries(n,
        # num_hash_lookahead_tokens=...) and get upstream's answer, the resend
        # boundary and the full prompt (vLLM #66234).
        from vllm.v1.kv_cache_interface import get_reusable_prefix_length

        resend = get_reusable_prefix_length(
            num_prompt_tokens, num_hash_lookahead_tokens=num_hash_lookahead_tokens
        )
        return resend, num_prompt_tokens
    if not use_eagle:
        # MERGE ITEM (a), retention=0 path (Claude 2026-12-14): port upstream's
        # boundary computation here. Upstream returns (resend, num_prompt_tokens)
        # — both the resend boundary AND the full-prompt extension boundary —
        # because a sibling that extends the prompt resumes at the full prompt,
        # and reachable_block_mask floors each to the hit alignment. The tetnic
        # resend-only boundary (num_prompt_tokens - max(1, lookahead)) dropped the
        # full-prompt boundary, so under sparse retention the boundary state block
        # that a extending request needs was never retained: the retention=0
        # snapshot-handoff test (block 3 at token 16) found no offload. Keep the
        # resend boundary (ours) AND add upstream's full-prompt boundary; the
        # dedup +_floor in reachable_block_mask makes the pair safe. The EAGLE and
        # positive-interval tetnic paths below are unchanged (ours).
        from vllm.v1.kv_cache_interface import get_reusable_prefix_length

        resend = get_reusable_prefix_length(
            num_prompt_tokens, num_hash_lookahead_tokens=num_hash_lookahead_tokens
        )
        return tuple(sorted({resend, num_prompt_tokens}))
    block = scheduler_block_size
    resend = (num_prompt_tokens - 1) // block * block
    extension = num_prompt_tokens // block * block
    return tuple(sorted({max(resend - block, 0), max(extension - block, 0)}))


class KVCacheCoordinator(ABC):
    """Coordinate the KV cache of different KV cache groups."""

    enable_partial_hash_hits = False

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_prefill_lookahead: int = 0,
        num_hash_lookahead_tokens: int = 0,
    ):
        self.kv_cache_config = kv_cache_config
        # The scheduling granularity (LCM of all group block sizes), must be a multiple
        # of the hash_block_size and the block size of each group.
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
        self.scheduler_block_size = scheduler_block_size
        # 0 = keep only semantic boundaries (replay / shared-prefix); None = dense.
        # Positive intervals apply only to sliding-window attention and must be a
        # multiple of `scheduler_block_size`.
        self.retention_interval = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )
        self.num_reprefillable_tokens = max(0, num_prefill_lookahead - 1)
        # Set by the scheduler from its connector: how far short of the prompt
        # end an external hit stops (``external_hit_reprefill_tokens``).
        self.external_hit_reprefill_tokens = 0

        layer_backing: dict[str, int] = {}
        for tensor in kv_cache_config.kv_cache_tensors:
            bid = getattr(tensor, "backing_id", 0)
            for name in tensor.layers:
                layer_backing[name] = bid
        group_backings = [
            layer_backing.get(group.layer_names[0], 0) if group.layer_names else 0
            for group in kv_cache_config.kv_cache_groups
        ]
        backing_n: dict[int, int] = {}
        for tensor in kv_cache_config.kv_cache_tensors:
            bid = getattr(tensor, "backing_id", 0)
            n = kv_cache_config.num_blocks_of(tensor)
            backing_n[bid] = n
        self._block_pools: dict[int, BlockPool] = {}
        # VLLM_KV_CORE=1: pool state lives in the C++ KV core (S1b).
        pool_cls = CoreBlockPool if kv_core_enabled() else BlockPool
        for bid in dict.fromkeys(group_backings):
            self._block_pools[bid] = pool_cls(
                num_gpu_blocks=backing_n.get(bid, kv_cache_config.num_blocks),
                enable_caching=enable_caching,
                hash_block_size=hash_block_size,
                enable_kv_cache_events=enable_kv_cache_events,
                metrics_collector=metrics_collector,
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            )
        # Primary pool: with page-class pools (more than one device backing) it
        # is the pool external transfer uses; the draft slab stays out. Else
        # the first pool, as before (HiSparse leads with its host group).
        device = [
            (bid, g)
            for bid, g in zip(group_backings, kv_cache_config.kv_cache_groups)
            if not g.host_resident
        ]
        transfer_bid = (
            next((bid for bid, g in device if g.enable_kv_transfer), None)
            if len({bid for bid, _ in device}) > 1
            else None
        )
        self.block_pool = (
            self._block_pools[transfer_bid]
            if transfer_bid is not None
            else next(iter(self._block_pools.values()))
        )

        # upstream graft: prefix-cache retention interval (0 = semantic
        # boundaries only, None = dense, positive = SWA-only multiple of
        # scheduler_block_size). Consumed by kv_cache_manager and
        # single_type_kv_cache_manager in the merged tree.
        self.retention_interval = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )
        self._group_backings = group_backings

        # KV cache group indices that get the EAGLE last-block drop.
        # Packed: marker groups from annotate; if none, non-mamba only.
        # Never include Mamba (Cycle 7b GPU prefix 0 vs Cycle 6 1568).
        _eagle_flags = eagle_group_ids_fallback(
            [g.is_eagle_group for g in kv_cache_config.kv_cache_groups],
            [
                issubclass(g.manager_cls, MambaManager)
                for g in kv_cache_config.kv_cache_groups
            ],
            use_eagle=use_eagle,
        )
        self.eagle_group_ids: set[int] = {
            i for i, f in enumerate(_eagle_flags) if f
        }
        # Our fallback (eagle_group_ids_fallback) never flags Mamba groups, so
        # upstream's flag-all-groups fallback (#61589) is not taken.
        # Lookahead hashes clear ``use_eagle``: groups stay flagged, none drops.
        self.drop_eagle_group_ids = self.eagle_group_ids if use_eagle else set()

        # During chunked prefill with EAGLE, the single next prefill lookahead
        # token past the chunk boundary is combined with the final hidden state
        # and written to the KV cache. Therefore, the final chunk token must be
        # excluded from prefix cache hits to prevent requests from acquiring the
        # KV cache slot polluted with the next prefill token, which may or may not
        # be present after the matching prefix. The last-block drop handles this
        # edge case. During multi-module MTP, the issue generalizes to a prefill
        # lookahead of num_speculative_tokens, so the dropped tail must be large
        # enough to contain them. Hits land on scheduler-block boundaries (see
        # `_cache_hit_alignment_tokens`), so the excluded tail is
        # scheduler_block_size, not the group's own block size.
        if (
            enable_caching
            and self.eagle_group_ids
            and scheduler_block_size < num_prefill_lookahead
        ):
            raise ValueError(
                f"Multi-module MTP with prefix caching requires scheduler_block_size"
                f" (={scheduler_block_size}) >= num_speculative_tokens"
                f" (={num_prefill_lookahead})."
            )

        self.single_type_managers = tuple(
            create_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=self._block_pools[self._group_backings[i]],
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
                scheduler_block_size=self.scheduler_block_size,
                needs_kv_cache_zeroing=self.kv_cache_config.needs_kv_cache_zeroing,
                retention_interval=self.retention_interval,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )
        # Match Mamba checkpoints to Eagle's attention replay boundary only
        # when a full-attention group is the one dropping the last block.
        # A draft-only SWA group (DFlash2) being eagle must not back the
        # target's mamba checkpoint off by a page — that zeros align hits.
        _n_groups = len(kv_cache_config.kv_cache_groups)
        fa_is_eagle = eagle_drop_mamba_checkpoint(
            [i in self.drop_eagle_group_ids for i in range(_n_groups)],
            [
                issubclass(
                    kv_cache_config.kv_cache_groups[i].manager_cls,
                    FullAttentionManager,
                )
                for i in range(_n_groups)
            ],
        )
        if fa_is_eagle:
            for manager in self.single_type_managers:
                if isinstance(manager, MambaManager):
                    manager.drop_eagle_checkpoint_block = True
        self.group_block_sizes = tuple(
            manager.block_size for manager in self.single_type_managers
        )
        # VLLM_KV_CORE_TABLES=1: per-request tables in the C++ core (S2.1),
        # attached by KVCacheManager once the coordinator is complete.
        self._core_tables: CoreTables | None = None

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        reachable_boundaries: Sequence[int] = (),
    ) -> int:
        """Get the number of device blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_local_computed_tokens: The number of local prefix-cache computed
                tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, apply the recycling-aware
                per-request admission cap (SWA / chunked-local). Set only by
                the full-sequence admission gate; per-step allocation must
                leave it False so the predictor matches `allocate_new_blocks`.
            prefill_end: The token index the request's prefill ends at, the
                same value the scheduler splits chunks against.
            num_prompt_tokens: Prompt token count of the request, used by Mamba
                to select reusable prefill checkpoints.
            reachable_boundaries: Token positions a sparse sliding-window
                manager's cached prefix can be hit at.

        Returns:
            The number of blocks to allocate.

        """
        return sum(
            self.get_num_blocks_to_allocate_per_manager(
                request_id,
                num_tokens,
                new_computed_blocks,
                num_encoder_tokens,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
                num_prompt_tokens=num_prompt_tokens,
                reachable_boundaries=reachable_boundaries,
            )
        )

    def get_num_blocks_to_allocate_per_manager(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        reachable_boundaries: Sequence[int] = (),
    ) -> list[int]:
        """Per-manager block counts. Independent slabs admit against each
        backing pool; overlay still sums onto one pool. `prefill_end` as in
        `get_num_blocks_to_allocate` (ignored under dense retention).
        """
        if self.retention_interval != 0:
            prefill_end = 0
        needs: list[int] = []
        # upstream's scalar accumulator for the Mamba branch; appended to
        # `needs` after the loop so the per-manager list stays complete.
        num_blocks_to_allocate = 0
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                needs.append(
                    manager.get_num_blocks_to_allocate(
                        request_id,
                        num_encoder_tokens,
                        [],
                        0,
                        0,
                        num_encoder_tokens,
                        apply_admission_cap=apply_admission_cap,
                    )
                )
            elif isinstance(manager, MambaManager):
                needs.append(
                    manager.get_num_blocks_to_allocate(
                        request_id,
                        num_tokens,
                        new_computed_blocks[i],
                        total_computed_tokens,
                        num_local_computed_tokens,
                        num_tokens_main_model,
                        apply_admission_cap=apply_admission_cap,
                        prefill_end=prefill_end,
                        num_prompt_tokens=num_prompt_tokens,
                        retention_interval=self.retention_interval,
                    )
                )
            else:
                needs.append(
                    manager.get_num_blocks_to_allocate(
                        request_id,
                        num_tokens,
                        new_computed_blocks[i],
                        total_computed_tokens,
                        num_local_computed_tokens,
                        num_tokens_main_model,
                        apply_admission_cap=apply_admission_cap,
                        prefill_end=prefill_end,
                        **(
                            {"reachable_boundaries": reachable_boundaries}
                            if isinstance(manager, SparseSlidingWindowManager)
                            else {}
                        ),
                    )
                )
        needs.append(num_blocks_to_allocate)
        return needs

    def pool_needs(self, needs: Sequence[int]) -> dict[int, int]:
        """Sum per-group block needs into per-pool needs, keyed by pool id."""
        need_by: dict[int, int] = {}
        for manager, n in zip(self.single_type_managers, needs):
            pid = id(manager.block_pool)
            need_by[pid] = need_by.get(pid, 0) + n
        return need_by

    def pools_empty(self) -> bool:
        """True when no block in any pool is held (cached-free counts as free)."""
        pools = {id(m.block_pool): m.block_pool for m in self.single_type_managers}
        return all(
            pool.get_num_free_blocks() >= pool.num_gpu_blocks - 1
            for pool in pools.values()
        )

    def pool_total_blocks(self) -> dict[int, int]:
        """Total blocks per pool, keyed by block-pool id (admission checks)."""
        return {
            id(m.block_pool): m.block_pool.num_gpu_blocks
            for m in self.single_type_managers
        }

    def pool_free_blocks(self) -> dict[int, int]:
        """Free blocks per pool, keyed by block-pool id (admission checks)."""
        return {
            id(m.block_pool): m.block_pool.get_num_free_blocks()
            for m in self.single_type_managers
        }

    def can_allocate_on_pools(
        self,
        needs: Sequence[int],
        watermark_blocks: int,
        reserved_blocks: int,
        pool_reserve: Mapping[int, int] | None = None,
    ) -> bool:
        need_by = self.pool_needs(needs)
        free_by: dict[int, int] = {}
        pool_n: dict[int, int] = {}
        for manager in self.single_type_managers:
            pid = id(manager.block_pool)
            free_by[pid] = manager.block_pool.get_num_free_blocks()
            pool_n[pid] = manager.block_pool.num_gpu_blocks
        cfg_n = max(self.kv_cache_config.num_blocks, 1)
        # Watermark and in-flight reserve are in units of the largest pool.
        # Scale both per pool (Cycle 64: an FA-sized watermark on the small SWA
        # pool refused work that fit), and skip pools this request draws
        # nothing from (a GPU reserve on a 3-block host pool refused HiSparse
        # imports; on page-class pools it would starve the draft pool).
        # `pool_reserve` is already per pool (the admission head's need), so
        # it is added unscaled.
        # 10-08 (Garkbit): log the exact per-pool terms on refusal — the
        # "never fits" incident refused a 54-block need against an empty
        # 544-block pool, which this check's arithmetic cannot explain.
        # (free, total, need, watermark, reserved+pool_reserve) per pool.
        checks: list[tuple[int, int, int, int, int, bool]] = []
        for pid, need in need_by.items():
            if need <= 0:
                continue
            watermark = int(watermark_blocks * pool_n[pid] / cfg_n)
            reserved = int(reserved_blocks * pool_n[pid] / cfg_n)
            if pool_reserve:
                reserved += pool_reserve.get(pid, 0)
            checks.append(
                (
                    free_by[pid],
                    pool_n[pid],
                    need,
                    watermark,
                    reserved,
                    can_allocate_pages(free_by[pid], need, watermark, reserved),
                )
            )
        if not all(c[5] for c in checks):
            # A refused request outranks held prompt states.
            if os.environ.get("VLLM_KV_HOLD_LOG", "0") == "1":
                logger.warning("prompt holds yield (request refused): %s",
                               [(c[0], c[1], c[2]) for c in checks])
            for manager in self.single_type_managers:
                release = getattr(manager, "release_prompt_state_holds", None)
                if release is not None:
                    release()
            # Rate-limited (audit 10-09): under backfill a waiting request is refused
            # on every scheduling step; log the terms at most once per second.
            now_m = time.monotonic()
            if now_m - getattr(self, "_last_refusal_log", 0.0) >= 1.0:
                self._last_refusal_log = now_m
                logger.warning(
                    "can_allocate_on_pools refused: (free, total, need, watermark, "
                    "reserved) per pool = %s; pool_reserve=%s",
                    [(f, t, n, w, r) for f, t, n, w, r, _ in checks],
                    dict(pool_reserve) if pool_reserve else None,
                )
        return all(c[5] for c in checks)

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_tokens_main_model: int = 0,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        """Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
            num_tokens_main_model: The target-token end of this step (upstream;
                0 = no unbacked leading blocks).
            skip_zeroing_group_ids: Groups whose external-token blocks are
                written by an async load and must not be zeroed.

        """
        # A running request is already tracked in num_cached_block and won't
        # have new prefix-cache hits, so this is a no-op for it.
        if any(
            request_id in manager.num_cached_block
            for manager in self.single_type_managers
        ):
            assert all(len(blocks) == 0 for blocks in new_computed_blocks)
            return

        # Two-phase allocation (issue #33775): first touch every group's local
        # cache-hit blocks, then allocate external blocks for every group. This
        # ensures an earlier group's external `get_new_blocks` cannot evict a
        # later group's not-yet-touched cache-hit blocks.
        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens > 0:
            for i, manager in enumerate(self.single_type_managers):
                manager.allocate_external_computed_blocks(
                    request_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                    record_for_zeroing=i not in skip_zeroing_group_ids,
                    num_tokens_main_model=num_tokens_main_model,
                )

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
        reachable_boundaries: Sequence[int] = (),
    ) -> tuple[list[KVCacheBlock], ...]:
        """Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            reachable_boundaries: Token positions a sparse sliding-window
                manager's cached prefix can be hit at.

        Returns:
            The new allocated blocks.

        """
        return tuple(
            manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
                **(
                    {"reachable_boundaries": reachable_boundaries}
                    if isinstance(manager, SparseSlidingWindowManager)
                    else {}
                ),
            )
            for manager in self.single_type_managers
        )

    def get_replay_boundaries(self, request: Request) -> tuple[int, ...]:
        """``replay_boundaries`` plus the capped external-hit resume point
        (see ``external_resume_boundary``)."""
        boundaries = replay_boundaries(
            request.num_prompt_tokens,
            self.scheduler_block_size,
            use_eagle=bool(self.drop_eagle_group_ids),
            num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
        )
        resume = self.external_resume_boundary(request)
        if not resume:
            return boundaries
        return tuple(sorted({*boundaries, resume}))

    def external_resume_boundary(self, request: Request) -> int:
        return external_resume_boundary(
            request.num_prompt_tokens,
            self.external_hit_reprefill_tokens,
            self.scheduler_block_size,
        )

    def get_num_cacheable_tokens(
        self, num_computed_tokens: int, kv_cache_group_id: int
    ) -> int:
        """Return the prefix eligible for hashing in this group."""
        # Only cache tokens with finalized KV. The last num_reprefillable_tokens
        # tokens can be re-prefilled during multi-module MTP.
        return max(0, num_computed_tokens - self.num_reprefillable_tokens)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).

        """
        boundaries = self.get_replay_boundaries(request)
        for group_id, manager in enumerate(self.single_type_managers):
            if not manager.enable_caching:
                continue
            manager.cache_blocks(
                request,
                self.get_num_cacheable_tokens(num_computed_tokens, group_id),
                retention_interval=self.retention_interval,
                replay_boundaries=boundaries,
            )

    def emit_cached_block_events(
        self, request: Request, computed_blocks: tuple[list[KVCacheBlock], ...]
    ) -> None:
        for group_idx, group_blocks in enumerate(computed_blocks):
            if group_blocks:
                manager = self.single_type_managers[group_idx]
                manager.block_pool.emit_cached_block_events(
                    request,
                    len(group_blocks),
                    manager.block_size,
                    group_idx,
                )

    def reset_prefix_cache(self) -> bool:
        """Reset each manager's pool once."""
        pools = dict.fromkeys(
            manager.block_pool for manager in self.single_type_managers
        )
        return all([pool.reset_prefix_cache() for pool in pools])

    def evict_uncomputed_blocks(
        self, request_id: str, num_computed_tokens: int
    ) -> None:
        """Evict cached blocks whose hashed prefix extends past
        `num_computed_tokens` (e.g. a request scheduled and then preempted in
        the same step before execution)."""
        for manager in self.single_type_managers:
            pool = manager.block_pool
            pool.evict_blocks(
                {
                    block.block_id
                    for block in manager.req_to_blocks.get(request_id, ())
                    if pool.is_block_unmaterialized(block)
                    and (block.block_hash_num_tokens or 0) > num_computed_tokens
                }
            )

    def cache_retained_blocks(self, request: Request) -> None:
        """Publish retained checkpoint keys without releasing blocks."""
        for manager in self.single_type_managers:
            manager.cache_retained_blocks(request)

    def free(self, request: Request) -> None:
        """Free the blocks for the request.

        Args:
            request: The request.

        """
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        # One chain across groups: a hybrid hit needs every group up to the
        # same position, so free tail-first by token position, not group by
        # group (which queued whole groups ahead of others; T14, upstream
        # #63851 does the same).
        self.block_pool.free_blocks(self.pop_blocks_for_free(request))

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Detach the request's blocks without releasing their references.

        Returns:
            The request's blocks in free order: tail-first by token position
            across groups (by the end token of each block). Pass the result
            to `block_pool.free_blocks` in the returned order (upstream #63851
            convention; the scheduler's deferred free relies on it).
        """
        if self._core_tables is not None:
            # Decode-resume clause inputs for the core's free (the request
            # boundary the python path's _decode_resume_block_idx uses):
            # processed tokens aligned down to the scheduler block size,
            # and the prompt length.
            processed = max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            )
            align = self.scheduler_block_size
            # The clause's release-first half runs only for finished frees
            # (the oracle's _deprioritize_superseded_state statuses); a
            # preempted request keeps the legacy free order.
            finished = request.status in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_REPETITION,
            )
            chain = self._core_tables.pop_chain(
                request.request_id,
                self.single_type_managers,
                resume_end=(processed // align) * align,
                prompt_end=request.num_prompt_tokens,
                finished=finished,
            )
            chain.reverse()  # token-position order -> free order
            return chain
        per_group = []
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
            # pop_blocks_for_free drops the leading null blocks (upstream
            # 19b0efce30); add them back so positions stay token positions.
            num_slots = len(manager.req_to_blocks.get(request.request_id, ()))
            blocks = manager.pop_blocks_for_free(request.request_id)
            per_group.append((manager.block_size, num_slots - len(blocks), blocks))
        if len(per_group) == 1:
            return per_group[0][2][::-1]
        keyed = [
            ((head + i + 1) * size, g, block)
            for g, (size, head, blocks) in enumerate(per_group)
            for i, block in enumerate(blocks)
        ]
        keyed.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [block for _, _, block in keyed]

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            processed_computed_tokens: Computed-token prefix length covering
                fully processed and committed tokens only (safe to free).
            num_prompt_tokens: Optional prompt length. R-SWA managers use this to
                free gap blocks between the prefill tail and decode window; other
                manager types ignore it.

        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """Get the blocks for the request."""
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Returns the per-group hit blocks, the hit length, and the number of
        `num_uncached_common_prefix_tokens` (a shared prefix that a
        sparse-retention group has not cached yet; 0 unless hybrid)."""
        pass

    def has_unmaterialized_hit(
        self,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
    ) -> bool:
        """Whether adopting `new_computed_blocks` would read a block cached in
        the current step before its contents are materialized on device."""
        return any(
            manager.has_unmaterialized_hit(blocks, num_local_computed_tokens)
            for manager, blocks in zip(self.single_type_managers, new_computed_blocks)
        )

    def new_step_starts(self) -> None:
        """Notify each pool and manager that a new step is starting."""
        self.block_pool.new_step_starts()
        for manager in self.single_type_managers:
            manager.new_step_starts()

    def defers_hit(
        self, new_computed_blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> bool:
        """Whether any group must wait a step to take this hit."""
        return any(
            manager.defers_hit(blocks)
            for manager, blocks in zip(
                self.single_type_managers, new_computed_blocks, strict=True
            )
        )


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        num_prefill_lookahead: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            num_prefill_lookahead=num_prefill_lookahead,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        num_prefill_lookahead: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            num_prefill_lookahead=num_prefill_lookahead,
        )
        self.group_block_size = self.kv_cache_config.kv_cache_groups[0].block_size
        self.manager_config = self.kv_cache_config.kv_cache_groups[0].manager_config
        self.dcp_world_size = self.single_type_managers[0].dcp_world_size
        self.pcp_world_size = pcp_world_size
        self.block_size = self.single_type_managers[0].block_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )
        # Single group; useless but just set ``use_eagle`` for consistency regardless.
        self.single_type_managers[0].use_eagle = 0 in self.drop_eagle_group_ids

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            block_size=self.group_block_size,
            manager_config=self.manager_config,
            drop_eagle_block=0 in self.drop_eagle_group_ids,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        # Single group: nothing "uncached common" -- no other group to lag it.
        return hit_blocks, hit_length, 0


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        num_prefill_lookahead: int = 0,
        allow_partial_hash_hits: bool = True,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            num_prefill_lookahead=num_prefill_lookahead,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        self.dcp_world_size = dcp_world_size
        # Only groups that participate in prefix caching must satisfy the
        # divisibility constraint; groups that opt out (e.g. circular buffers
        # such as the GLM-5.3-Flash indexer tail) are scratch and excluded.
        cacheable_block_sizes = [
            manager.block_size
            for manager, group in zip(
                self.single_type_managers, kv_cache_config.kv_cache_groups
            )
            if group.prefix_cacheable
        ]
        assert all(
            block_size % hash_block_size == 0 for block_size in cacheable_block_sizes
        ), (
            "Each KV cache group's real block_size must be divisible by "
            f"hash_block_size. block_sizes={cacheable_block_sizes}, "
            f"hash_block_size={hash_block_size}"
        )
        for g in kv_cache_config.kv_cache_groups:
            replicated = not g.dcp_sharded
            if pcp_world_size > 1:
                assert issubclass(g.manager_cls, FullAttentionManager) or (
                    replicated
                    and all(
                        isinstance(spec, AttentionSpec)
                        for spec in g.kv_cache_specs.values()
                    )
                ), "PCP only supports full attention and replicated draft groups."
            if dcp_world_size > 1:
                assert issubclass(g.manager_cls, FullAttentionManager) or replicated, (
                    "DCP with hybrid KV cache layouts only supports "
                    "full-attention, Mamba, and replicated draft groups, got: "
                    f"{g.manager_cls.__name__}."
                )
        # Fine-grained hash hits require compatible cache managers in every
        # group. TP needs hashing finer than the Mamba block;
        # DCP accepts equality because it scales the effective full-attention
        # block instead.
        self.enable_partial_hash_hits = (
            allow_partial_hash_hits
            and partial_hash_hits_enabled(
                kv_cache_config.kv_cache_groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in self.single_type_managers],
            )
        )
        if self.enable_partial_hash_hits and any(
            isinstance(manager, SlidingWindowManager) and g in self.drop_eagle_group_ids
            for g, manager in enumerate(self.single_type_managers)
        ):
            # Fine-grained SWA hits exist only without the EAGLE block drop
            # (SlidingWindowManager._find_fine_grained_hit); keep block-aligned.
            logger.info(
                "Disabling fine-grained prefix-cache hits: an EAGLE sliding-window "
                "group needs block-aligned lookups."
            )
            self.enable_partial_hash_hits = False
        cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = cache_hit_alignment_tokens
        self.verify_and_split_kv_cache_groups()

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        # Fine-grained partial hits may return hash-block-aligned lengths;
        # otherwise it must stay scheduler-block-aligned.
        return (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.scheduler_block_size
        )

    def verify_and_split_kv_cache_groups(self) -> None:
        """Groups KV cache groups by their manager policy for efficient batch processing
        during cache hit lookup.
        """
        # Groups that opt out of prefix caching (e.g. circular buffers) hold
        # per-request scratch and never take part in hit lookup; their slot in
        # the per-group hit tuple stays empty.
        # tetnic: TODO(WP2|WP3|WP4) — lost intra-split veto for _lookup_group_ids
        # (old: 3feb83c1137bdf0eb6c6820150eb25e2b3f04c18 vllm/v1/core/kv_cache_coordinator.py:1017-1050)
        groups = self.kv_cache_config.kv_cache_groups
        self.attention_groups = [
            g._replace(
                use_eagle=any(i in self.drop_eagle_group_ids for i in g.group_ids)
            )
            for g in prefix_lookup_groups(groups)
        ]

        assert self.attention_groups, (
            "HybridKVCacheCoordinator requires at least one cacheable group."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
        )

        # Dense reference group for per-group lookups (None when the model
        # has no full-attention layers): full attention is downward-closed,
        # so any group reporting a longer per-group hit implies the union of
        # per-group hits is not consistent at a single boundary (#46453).
        first = self.attention_groups[0]
        self.full_attention_group_id: int | None = (
            first.group_ids[0]
            if issubclass(first.manager_cls, FullAttentionManager)
            else None
        )

        # Propagate the eagle bit to each manager (default to ``use_eagle=False``).
        for group in self.attention_groups:
            if group.use_eagle:
                for gid in group.group_ids:
                    self.single_type_managers[gid].use_eagle = True

        # VLLM_KV_CORE_TABLES=1: the fixed point below runs in the core
        # (S5b.1); rebuilt whenever the lookup groups change.
        from vllm.v1.core.kv_core_tables import build_core_lookup

        self._core_lookup = build_core_lookup(self)

    def restrict_hit_lookup(self, group_ids: Iterable[int]) -> None:
        """Look up prefix hits only in ``group_ids``; others keep an empty slot.

        A host tier that stores only the transferable pool must not let a
        group it never stores (the draft slab) veto every hit.
        """
        self._lookup_group_ids = frozenset(group_ids)
        self.verify_and_split_kv_cache_groups()

    def _align_cacheable(self, num_tokens: int) -> int:
        """Largest prefix of `num_tokens` a future cache hit could match.

        Hits are `scheduler_block_size`-aligned (see
        `find_longest_cache_hit`) unless fine-grained partial hash hits are
        enabled, in which case no rounding applies -- rounding even to
        `hash_block_size` would re-register a privatized Mamba tail.
        """
        if self.enable_partial_hash_hits:
            return num_tokens
        return round_down(num_tokens, self.scheduler_block_size)

    def get_num_cacheable_tokens(
        self, num_computed_tokens: int, kv_cache_group_id: int
    ) -> int:
        cached_num_computed_tokens = self._align_cacheable(num_computed_tokens)
        manager = self.single_type_managers[kv_cache_group_id]
        # EAGLE matches one block past the aligned boundary, then drops it.
        if manager.use_eagle and cached_num_computed_tokens > 0:
            num_finalized_computed_tokens = max(
                0, num_computed_tokens - self.num_reprefillable_tokens
            )
            return min(
                num_finalized_computed_tokens,
                self._align_cacheable(num_finalized_computed_tokens)
                + manager.block_size,
            )
        return cached_num_computed_tokens

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the reconciled (combined) cache hit.
                - `num_uncached_common_prefix_tokens`: a shared prefix that a
                  sparse-retention group has not cached yet (0 unless hybrid).

        """
        if self._core_lookup is not None:
            return self._core_lookup.find(
                block_hashes,
                max_cache_hit_length,
                lambda: self._find_longest_cache_hit_python(
                    block_hashes, max_cache_hit_length
                ),
            )
        return self._find_longest_cache_hit_python(block_hashes, max_cache_hit_length)

    def _find_longest_cache_hit_python(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups
        hit_length_by_group: list[int] = [0] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0].manager_cls, FullAttentionManager
        )

        # Attention-group indices whose EAGLE drop is verified at the current
        # ``curr_hit_length``. Each eagle group applies the drop at most once
        # per candidate length (see issue #32802).
        eagle_verified: set[int] = set()

        while True:
            curr_hit_length = hit_length

            for idx, (manager_config, block_size, group_ids, use_eagle) in enumerate(
                self.attention_groups
            ):
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                # DCP/PCP shard each block's KV across ranks, so the manager's
                # effective block size may exceed the spec's.
                group_block_size = self.single_type_managers[first_group_id].block_size
                cached_blocks = hit_blocks_by_group[first_group_id]
                if (
                    issubclass(manager_cls, FullAttentionManager)
                    and cached_blocks is not None
                ):
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    curr_hit_length = min(
                        curr_hit_length, hit_length_by_group[first_group_id]
                    )
                    continue

                drop_eagle_block = use_eagle and idx not in eagle_verified

                _max_length = curr_hit_length
                # Eagle matches one extra drop unit (one hash unit for
                # fine-grained managers, else one cache block) and then drops
                # it, landing back at the candidate length. No margin for
                # mamba: its finder never drops (draft models have no mamba
                # layers), so the hit would grow past the candidate.
                if drop_eagle_block and not issubclass(manager_cls, MambaManager):
                    eagle_margin = eagle_proof_margin(
                        group_block_size,
                        self.hash_block_size,
                        self.enable_partial_hash_hits
                        and manager_cls.supports_fine_grained_hash_lookup,
                    )
                    _max_length = min(
                        curr_hit_length + eagle_margin,
                        len(block_hashes) * self.hash_block_size,
                    )
                hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=block_hashes,
                    max_length=_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.single_type_managers[first_group_id].block_pool,
                    block_size=block_size,
                    manager_config=manager_config,
                    drop_eagle_block=drop_eagle_block,
                    alignment_tokens=self._cache_hit_alignment_tokens,
                    dcp_world_size=self.single_type_managers[
                        first_group_id
                    ].dcp_world_size,
                    pcp_world_size=self.single_type_managers[
                        first_group_id
                    ].pcp_world_size,
                )
                trace = getattr(self, "_s5d_trace", None)
                if trace is not None:
                    # TETNIC_S5D_DEBUG (host-tier manager): per-type finder result.
                    trace.append((idx, manager_config.manager_cls.__name__, tuple(group_ids),
                                  _max_length, _new_hit_length))
                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    # length shrunk; invalidate previous eagle verifications
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks
                    hit_length_by_group[group_id] = _new_hit_length

                longest_hit_length = max(longest_hit_length, curr_hit_length)

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate every full-attention group (target and draft) blocks
        # to final hit_length. Cover (need_pages), not prefix (full_pages):
        # a fine-grained hit of T=20 with page=16 still occupies the partial
        # last page. Anonymous cdiv skipped the FA-short / null-0 CHECKs.
        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            manager = self.single_type_managers[group.group_ids[0]]
            if manager.retains_longer_hit:
                continue
            group_block_size = manager.block_size
            num_blocks = cdiv(hit_length, group_block_size)
            partial_hash = (
                block_hashes[hit_length // self.hash_block_size - 1]
                if hit_length % group_block_size != 0
                else None
            )
            block_pool = manager.block_pool
            for group_id in group.group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]
                    if (
                        partial_hash is not None
                        and blks
                        and block_pool.is_block_unmaterialized(blks[-1])
                    ):
                        # Full attention is downward-closed only for
                        # materialized blocks: an unmaterialized block from
                        # this step cannot back a pre-forward CoW. Fall back to
                        # an already-materialized partial block at `hit_length`
                        # if one is cached.
                        cached = block_pool.get_cached_block(partial_hash, [group_id])
                        if cached and not block_pool.is_block_unmaterialized(cached[0]):
                            blks[-1] = cached[0]
        # Uncached shared prefix detection: if any attn. group cached a longer
        # prefix than the reconciled hit, it is an uncached common prefix across
        # requests that a sparse-retention group hasn't cached yet.
        num_uncached_common_prefix_tokens = longest_hit_length - hit_length
        cache_hit_blocks = tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        )
        return cache_hit_blocks, hit_length, num_uncached_common_prefix_tokens

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Like find_longest_cache_hit but evaluates each group independently.

        Returns:
            (blocks_per_group, hit_lengths_per_group)

        """
        if self._core_lookup is not None:
            return self._core_lookup.find_per_group(
                block_hashes,
                max_cache_hit_length,
                lambda: self._find_longest_cache_hit_per_group_python(
                    block_hashes, max_cache_hit_length
                ),
            )
        return self._find_longest_cache_hit_per_group_python(
            block_hashes, max_cache_hit_length
        )

    def _find_longest_cache_hit_per_group_python(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups

        for manager_config, block_size, group_ids, use_eagle in self.attention_groups:
            manager_cls = manager_config.manager_cls
            manager = self.single_type_managers[group_ids[0]]
            lookup_length = max_cache_hit_length
            if use_eagle and not issubclass(manager_cls, MambaManager):
                eagle_margin = eagle_proof_margin(
                    manager.block_size,
                    self.hash_block_size,
                    self.enable_partial_hash_hits
                    and manager_cls.supports_fine_grained_hash_lookup,
                )
                lookup_length = min(
                    max_cache_hit_length + eagle_margin,
                    len(block_hashes) * self.hash_block_size,
                )
            blocks, group_hit = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,
                max_length=lookup_length,
                kv_cache_group_ids=group_ids,
                block_pool=manager.block_pool,
                block_size=block_size,
                manager_config=manager_config,
                drop_eagle_block=use_eagle,
                alignment_tokens=self._cache_hit_alignment_tokens,
                dcp_world_size=manager.dcp_world_size,
                pcp_world_size=manager.pcp_world_size,
            )
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit

        return tuple(hit_blocks), tuple(hit_lengths)


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_in_flight_tokens: int,
    use_eagle: bool,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    pcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
    num_prefill_lookahead: int = 0,
    allow_partial_hash_hits: bool = True,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            num_prefill_lookahead=num_prefill_lookahead,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            num_prefill_lookahead=num_prefill_lookahead,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        use_eagle,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        pcp_world_size=pcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        num_prefill_lookahead=num_prefill_lookahead,
        allow_partial_hash_hits=allow_partial_hash_hits,
    )

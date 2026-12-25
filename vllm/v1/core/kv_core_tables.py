# SPDX-License-Identifier: Apache-2.0
"""Per-request block tables in the tetnic C++ KV core (``VLLM_KV_CORE_TABLES=1``).

Stage S2.1 of progress-reports/2026-09-25-kv-core-cpp-design.md. The core
(``vllm._kv_core_C.RequestTables``, ``csrc/kv_core/req_tables.h``) owns each
request's block table per group and the page decisions: how many pages a
step takes, prefix-hit adoption, allocation (incl. copy-on-write of a partial
tail and Mamba "align" state / spec-scratch handling), freeing pages that
left the window, and the tail-first free chain across groups. The managers
keep their signatures; Python keeps what needs request objects (hashing,
key registration, KV events) and the lists the worker drains (CoW copies,
zeroing ids). ``req_to_blocks`` / ``num_cached_block`` / ``_partial_hit_reqs``
become views of the core's tables.

Scope is what prod runs (full attention, sliding window, Mamba "align"
without prefill-checkpoint blocks, on ``CoreBlockPool``s, no DCP/PCP, no
no metrics collector; any retention interval; KV connectors (external
tokens) included). Anything else keeps the Python
managers, which also stay the oracle (§9.4).
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import KVCacheBlock, trim_null_head
from vllm.v1.core.kv_core_pool import CoreBlockPool, kv_core_enabled
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

logger = init_logger(__name__)

_FULL, _SLIDING, _MAMBA_ALIGN = 0, 1, 2


def kv_core_tables_requested() -> bool:
    return os.environ.get("VLLM_KV_CORE_TABLES", "0") == "1"


class CoreTables:
    """The coordinator's ``RequestTables`` plus the request id -> handle map."""

    def __init__(self, managers: Sequence[SingleTypeKVCacheManager]) -> None:
        from vllm._kv_core_C import RequestTables

        kinds, windows, extras, specs = [], [], [], []
        for m in managers:
            if isinstance(m, MambaManager):
                kinds.append(_MAMBA_ALIGN)
                windows.append(0)
                extras.append(0)
                specs.append(m.num_speculative_blocks)
            elif isinstance(m, SlidingWindowManager):
                kinds.append(_SLIDING)
                windows.append(m.sliding_window)
                extras.append(m.extra_retained_tokens)
                specs.append(0)
            else:
                kinds.append(_FULL)
                windows.append(0)
                extras.append(0)
                specs.append(0)
        self.pools: list[CoreBlockPool] = [m.block_pool for m in managers]  # type: ignore[misc]
        self.t = RequestTables(
            kinds,
            [m.block_size for m in managers],
            windows,
            extras,
            specs,
            [p._core for p in self.pools],
        )
        self.handles: dict[str, int] = {}

    def handle(self, request_id: str) -> int:
        h = self.handles.get(request_id)
        if h is None:
            h = self.handles[request_id] = self.t.open()
        return h

    def blocks(self, g: int, ids: Sequence[int]) -> list[KVCacheBlock]:
        pool_blocks = self.pools[g].blocks
        return [pool_blocks[i] for i in ids]

    def pop_chain(
        self,
        request_id: str,
        managers: Sequence[SingleTypeKVCacheManager],
        resume_end: int = 0,
        prompt_end: int = 0,
        finished: bool = True,
    ) -> list[KVCacheBlock]:
        """Every group's blocks in token-position order (tail-first when
        reversed, T14); the request's tables are gone afterwards.
        ``resume_end`` / ``prompt_end`` feed the core's decode-resume
        clause (csrc/kv_core RequestTables::pop); 0 / 0 = legacy free.
        ``finished`` gates the clause's release-first half on the same
        request statuses the oracle's _deprioritize_superseded_state
        uses (a preempted free keeps the legacy order)."""
        for m in managers:
            m._on_pop(request_id)  # type: ignore[attr-defined]
            # The parents' pop_blocks_for_free do this python-side
            # per-request cleanup alongside their block pop. The tables
            # path pops the C tables here (the managers' own
            # pop_blocks_for_free is bypassed by the coordinator's
            # tables branch), so replicate the bookkeeping: a stale
            # _mid_block_states / _decode_resume_blocks entry would
            # survive its request (measured: a mid-block record from a
            # preempted life suppressed the re-admission's
            # decode-resume keying; the stale-pin twin: a pin inherited
            # by a reused request id). getattr-guarded: only the managers
            # that carry a given dict clean it.
            if getattr(m, "prefix_caching", False):
                for _name in (
                    "last_state_block_idx",
                    "_num_retired_blocks",
                    "_decode_resume_blocks",
                    "_mid_block_states",
                    "_producer_partial_tail_reqs",
                    "_req_hit",
                    "_req_tip",
                ):
                    _d = getattr(m, _name, None)
                    if isinstance(_d, dict):
                        _d.pop(request_id, None)
                _ars = getattr(m, "_allocated_block_reqs", None)
                if _ars is not None:
                    _ars.discard(request_id)
                _pbo = getattr(m, "_pending_boundary_state_offloads", None)
                if _pbo:
                    m._pending_boundary_state_offloads = [
                        entry for entry in _pbo if entry[0] != request_id
                    ]
        # The C clause (release-first = deprioritize superseded retired
        # states) must be live exactly when the python oracle's is:
        # keep_decode_resume_state (caching on, interval 0). The
        # coordinator does not see that per-manager rule, so gate it
        # here: dense retention (interval != 0) must free in the legacy
        # order on both sides (measured: the ungated clause reordered
        # the core free list vs the oracle on the dense prod case).
        if resume_end and not any(
            getattr(m, "keep_decode_resume_state", False) for m in managers
        ):
            resume_end = 0
            prompt_end = 0
        h = self.handles.pop(request_id, None)
        if h is None:
            return []
        groups, ids = self.t.pop_chain(h, resume_end, prompt_end, finished)
        self.t.close(h)
        pools = self.pools
        # Drop each group's leading null blocks, as the Python managers do
        # (upstream 19b0efce30); the chain keeps their positions. Nulls are
        # never pooled, so this changes no free order.
        chain: list[KVCacheBlock] = []
        started: set[int] = set()
        for g, i in zip(groups, ids):
            block = pools[g].blocks[i]
            if g not in started:
                if block.is_null:
                    continue
                started.add(g)
            chain.append(block)
        return chain


class _BlocksView:
    """``req_to_blocks`` (a defaultdict in Python) over the core's tables."""

    def __init__(self, tables: CoreTables, g: int) -> None:
        self._tables = tables
        self._g = g

    def _ids(self, request_id: str) -> list[int] | None:
        h = self._tables.handles.get(request_id)
        if h is None or not self._tables.t.present(h, self._g):
            return None
        return self._tables.t.ids(h, self._g)

    def get(self, request_id: str, default=None):
        ids = self._ids(request_id)
        return default if ids is None else self._tables.blocks(self._g, ids)

    def __getitem__(self, request_id: str) -> list[KVCacheBlock]:
        # defaultdict semantics: reading creates the (empty) table.
        h = self._tables.handle(request_id)
        self._tables.t.ensure(h, self._g)
        return self._tables.blocks(self._g, self._tables.t.ids(h, self._g))

    def __contains__(self, request_id: object) -> bool:
        return isinstance(request_id, str) and self._ids(request_id) is not None

    def __len__(self) -> int:
        return self._tables.t.num_present(self._g)

    def __iter__(self) -> Iterator[str]:
        return (r for r in list(self._tables.handles) if r in self)

    def items(self) -> Iterator[tuple[str, list[KVCacheBlock]]]:
        for request_id in list(self._tables.handles):
            blocks = self.get(request_id)
            if blocks is not None:
                yield request_id, blocks


class _CachedView:
    """``num_cached_block``: present only while the request is running here."""

    def __init__(self, tables: CoreTables, g: int) -> None:
        self._tables = tables
        self._g = g

    def get(self, request_id: str, default=None):
        h = self._tables.handles.get(request_id)
        n = -1 if h is None else self._tables.t.num_cached(h, self._g)
        return default if n < 0 else n

    def __getitem__(self, request_id: str) -> int:
        n = self.get(request_id)
        if n is None:
            raise KeyError(request_id)
        return n

    def __setitem__(self, request_id: str, n: int) -> None:
        self._tables.t.set_num_cached(self._tables.handle(request_id), self._g, n)

    def __contains__(self, request_id: object) -> bool:
        return isinstance(request_id, str) and self.get(request_id) is not None

    def __len__(self) -> int:
        return sum(1 for r in self._tables.handles if r in self)


class _PartialView:
    """``_partial_hit_reqs``: the pending partial tail (index, source block)."""

    def __init__(self, tables: CoreTables, g: int) -> None:
        self._tables = tables
        self._g = g

    def get(self, request_id: str, default=None):
        h = self._tables.handles.get(request_id)
        if h is None:
            return default
        idx, src = self._tables.t.partial(h, self._g)
        if idx < 0:
            return default
        return idx, self._tables.pools[self._g].blocks[src]

    def __contains__(self, request_id: object) -> bool:
        return isinstance(request_id, str) and self.get(request_id) is not None

    def __setitem__(self, request_id: str, value: tuple[int, KVCacheBlock]) -> None:
        idx, block = value
        h = self._tables.handle(request_id)
        self._tables.t.set_partial(h, self._g, idx)
        assert self._tables.t.partial(h, self._g) == (idx, block.block_id)


class _TableManagerMixin:
    """Table-backed ``SingleTypeKVCacheManager`` methods (FA and SWA; Mamba
    adds its bits below). Only valid after ``_attach``."""

    __slots__ = ()

    _tables: CoreTables
    _g: int

    def _attach(self, tables: CoreTables, g: int) -> None:
        self._tables = tables
        self._g = g
        self.req_to_blocks = _BlocksView(tables, g)  # type: ignore[assignment]
        self.num_cached_block = _CachedView(tables, g)  # type: ignore[assignment]
        self._partial_hit_reqs = _PartialView(tables, g)  # type: ignore[assignment]

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        # prefill_end only places Mamba prefill checkpoint blocks, which the
        # core does not serve (unsupported_reason), so it is ignored here.
        cap = self.max_admission_blocks_per_request  # type: ignore[attr-defined]
        return self._tables.t.need(
            self._tables.handle(request_id),
            self._g,
            num_tokens,
            [b.block_id for b in new_computed_blocks],
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            int(cap) if apply_admission_cap and cap is not None else 0,
        )

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        self._tables.t.add_hits(
            self._tables.handle(request_id),
            self._g,
            [b.block_id for b in new_computed_blocks],
            num_local_computed_tokens,
            num_external_computed_tokens,
        )

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
        num_tokens_main_model: int = 0,
    ) -> None:
        # The core owns unbacked (null) page layout; it takes no main-model
        # token count, so the upstream-only parameter is accepted and unused.
        pool: CoreBlockPool = self.block_pool  # type: ignore[assignment]
        fresh, evicted = self._tables.t.add_external(
            self._tables.handle(request_id),
            self._g,
            num_local_computed_tokens,
            num_external_computed_tokens,
            pool.enable_kv_cache_events,
        )
        pool.adopt_new_blocks(fresh, evicted)
        # An async load writes these pages: zeroing them too would race the DMA
        # (upstream skip_zeroing_group_ids intent).
        if self._record_new_block_ids and record_for_zeroing:  # type: ignore[attr-defined]
            self.new_block_ids.extend(fresh)  # type: ignore[attr-defined]

    def allocate_new_blocks(
        self, request_id: str, num_tokens: int, num_tokens_main_model: int
    ) -> list[KVCacheBlock]:
        pool: CoreBlockPool = self.block_pool  # type: ignore[assignment]
        returned, fresh, src, dst, move_keys, evicted = self._tables.t.allocate(
            self._tables.handle(request_id),
            self._g,
            num_tokens,
            num_tokens_main_model,
            pool.enable_kv_cache_events,
        )
        pool.adopt_new_blocks(fresh, evicted)
        blocks = pool.blocks
        if dst:
            self._on_cow(request_id, blocks[src], blocks[dst], move_keys)
        if self._record_new_block_ids:  # type: ignore[attr-defined]
            self.new_block_ids.extend(fresh[1:] if dst else fresh)  # type: ignore[attr-defined]
        return [blocks[i] for i in returned]

    def _on_cow(
        self,
        request_id: str,
        src: KVCacheBlock,
        dst: KVCacheBlock,
        move_keys: bool,
    ) -> None:
        self._pending_cow_copies.append((src, dst))  # type: ignore[attr-defined]
        self.new_block_ids.append(dst.block_id)  # type: ignore[attr-defined]

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        # Decode-resume clause input (csrc/kv_core RequestTables::
        # remove_skipped). The held index is the oracle's STICKY pin:
        # MambaManager.remove_skipped_blocks updates _decode_resume_blocks
        # only while the current boundary state is valid, and a stale pin
        # keeps protecting the held state afterwards (it is cleared only
        # on pop). Mirror that exactly — run the oracle's own
        # _decode_resume_block_idx (which carries the oracle's guards:
        # mid-block states and null blocks return None), keep the previous
        # pin when the current one is None, translate pin ->
        # resume_end = (pin+1) * block_size so the core's
        # resume_end/s.page-1 lands on the same state. 0 while the clause
        # is off (no caching, retention interval, no prompt length);
        # getattr-ed because the full/SWA managers carry none of this.
        translate = getattr(self, "_decode_resume_block_idx", None)
        resume_end = 0
        if (
            translate is not None
            and getattr(self, "keep_decode_resume_state", False)
            and num_prompt_tokens is not None
        ):
            pin = self._decode_resume_blocks.get(request_id)
            idx = translate(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            blocks = self.req_to_blocks.get(request_id, [])
            if idx is not None and idx < len(blocks) and not blocks[idx].is_null:
                pin = idx
                self._decode_resume_blocks[request_id] = idx
            if pin is not None:
                resume_end = (pin + 1) * self.block_size
        self._tables.t.remove_skipped(
            self._tables.handle(request_id),
            self._g,
            processed_computed_tokens,
            resume_end,
            num_prompt_tokens if num_prompt_tokens is not None else 0,
        )

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        # The coordinator's tables branch frees through
        # CoreTables.pop_chain, which does the python-side per-request
        # state cleanup (mirroring the parents' pop_blocks_for_free)
        # alongside the C table pop.
        self._on_pop(request_id)
        h = self._tables.handles.get(request_id)
        if h is None:
            return []
        return trim_null_head(
            self._tables.blocks(self._g, self._tables.t.pop(h, self._g))
        )

    def _on_pop(self, request_id: str) -> None:
        return None


class CoreFullAttentionManager(_TableManagerMixin, FullAttentionManager):
    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:
        return self._tables.t.common_prefix_blocks(
            self._tables.handle(running_request_id), self._g
        )


class CoreSlidingWindowManager(_TableManagerMixin, SlidingWindowManager):
    def _on_pop(self, request_id: str) -> None:
        self._release_after_request_pages(request_id)


class CoreMambaManager(_TableManagerMixin, MambaManager):
    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        # spec-split: the coordinator forwards the tip's Mamba kwargs; the
        # production formula (below) consumes them for prefill checkpoint
        # placement, which the core does not serve (unsupported_reason), so
        # they are inert here, like prefill_end.
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> int:
        if new_computed_blocks and self.block_pool.is_block_unmaterialized(
            new_computed_blocks[-1]
        ):
            # A block cached this step holds no contents on device until this
            # step's forward: not now. The pool's materialization tracking is
            # the production predicate (see `KVCacheManager.allocate_slots`,
            # which refuses unmaterialized hits); the hash-based
            # `cached_blocks_this_step` over-refuses a state block whose
            # contents were materialized under an earlier hash and is re-keyed
            # this step (sparse retention, mamba retention 0).
            return self.block_pool.num_gpu_blocks + 1
        # Count with the production MambaManager formula, not the mixin's
        # C++ need(): the shipped .so predates the tip's external-hit
        # computation (upstream MambaManager.get_num_blocks_to_allocate,
        # `total_computed_tokens > num_local_computed_tokens` branch, which
        # takes the adopted state block on top of `need_pages(tc)` outside
        # the per-step cap), so the table over-requests on tc>lc state hits
        # (need 3 where production requests 2) and refuses allocations that
        # must succeed. Core-only divergences of the Python formula stay
        # inert: the core never serves prefill checkpoints, so
        # _select_prefill_checkpoint is 0; and the C++ allocate does not
        # populate _allocated_block_reqs, which only would matter with
        # num_speculative_blocks > 0 (table_cap 1+spec vs 1).
        return MambaManager.get_num_blocks_to_allocate(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
            num_prompt_tokens=num_prompt_tokens,
            retention_interval=retention_interval,
        )

    def _on_cow(
        self,
        request_id: str,
        src: KVCacheBlock,
        dst: KVCacheBlock,
        move_keys: bool,
    ) -> None:
        self._pending_cow_copies.append((src, dst))
        if not move_keys:
            return
        # Running request: the cache entry moves to the private copy; the
        # queued copy fills it before this step's forward overwrites src.
        self.block_pool.move_block_hashes(src, dst)
        self._hold_moved_state(request_id, dst)
        producer_tail = self._producer_partial_tail_reqs.pop(request_id, None)
        if producer_tail is not None:
            marker_block, boundary_tokens = producer_tail
            assert marker_block is src
            self._pending_boundary_state_offloads.append(
                (request_id, self.kv_cache_group_id, dst, boundary_tokens)
            )
        if dst.block_hash is not None:
            self.cached_blocks_this_step.add(dst.block_hash)

    def _on_pop(self, request_id: str) -> None:
        # Before pop_chain's reclaim, which only takes back unreferenced states.
        self.release_prompt_state_holds(request_id)
        # upstream replaced the per-request _checkpoints with detached prefill
        # checkpoints: roll back an un-drained one exactly as the Python path
        # does (pop first, so the step-start sweep cannot release it twice).
        if (
            pending_ckpt := self._pending_prefill_checkpoints.pop(request_id, None)
        ) is not None:
            self.block_pool._maybe_evict_cached_block(pending_ckpt[1])
            self.block_pool.free_blocks([pending_ckpt[1]])
        self._producer_partial_tail_reqs.pop(request_id, None)
        self._pending_boundary_state_offloads = [
            entry
            for entry in self._pending_boundary_state_offloads
            if entry[0] != request_id
        ]


_TABLE_CLASSES: dict[type, type] = {
    FullAttentionManager: CoreFullAttentionManager,
    SlidingWindowManager: CoreSlidingWindowManager,
    MambaManager: CoreMambaManager,
}


def unsupported_reason(coordinator: KVCacheCoordinator) -> str | None:
    """Every reason the core tables cannot serve this coordinator, or None.
    (Retention intervals only shape which pages ``cache_blocks`` keys, which
    stays Python over the table views, so they are in scope.)"""
    reasons = []
    if not kv_core_enabled():
        reasons.append("VLLM_KV_CORE is not 1")
    for g, m in enumerate(coordinator.single_type_managers):
        if type(m) not in _TABLE_CLASSES:
            reasons.append(f"group {g}: {type(m).__name__}")
            continue
        if not isinstance(m.block_pool, CoreBlockPool):
            reasons.append(f"group {g}: pool is not a CoreBlockPool")
        elif m.block_pool.metrics_collector is not None:
            reasons.append(f"group {g}: KV cache metrics collector")
        if m.dcp_world_size != 1 or m.pcp_world_size != 1:
            reasons.append(f"group {g}: DCP/PCP")
        if isinstance(m, MambaManager) and (
            not m.prefix_caching or m.has_prefill_checkpoint_blocks
        ):
            reasons.append(
                f"group {g}: Mamba prefix caching {m.prefix_caching} / checkpoint blocks"
            )
    return "; ".join(dict.fromkeys(reasons)) or None


def maybe_attach(coordinator: KVCacheCoordinator) -> bool:
    """Swap the coordinator's managers onto the core tables if requested and
    in scope. Must run before any request is seen."""
    if not kv_core_tables_requested():
        return False
    reason = unsupported_reason(coordinator)
    if reason is not None:
        logger.warning("kv_core tables not used (%s); Python managers", reason)
        return False
    managers = coordinator.single_type_managers
    assert all(not m.req_to_blocks for m in managers), "attach before any request"
    tables = CoreTables(managers)
    table_managers = []
    for g, m in enumerate(managers):
        # Same state, table-backed class (the ABC layout forbids __class__
        # assignment). Only the coordinator holds manager instances here;
        # SpecGroup keeps classes, whose classmethods are inherited unchanged.
        tm = object.__new__(_TABLE_CLASSES[type(m)])
        tm.__dict__.update(m.__dict__)
        tm._attach(tables, g)
        table_managers.append(tm)
    coordinator.single_type_managers = tuple(table_managers)
    coordinator._core_tables = tables
    logger.info_once("kv_core: per-request block tables owned by the C++ core")
    return True


class CoreLookup:
    """The hybrid coordinator's prefix lookup in the core (S5b.1,
    ``csrc/kv_core/hybrid_lookup.h``): one implementation for the GPU tier and
    the host tier's coordinator. ``VLLM_KV_CORE_LOOKUP_CHECK=1`` also runs the
    Python fixed point and raises on any difference (lab / tests)."""

    def __init__(self, coordinator: KVCacheCoordinator, core_lookup) -> None:
        self._coordinator = coordinator
        self._lookup = core_lookup
        self._check = os.environ.get("VLLM_KV_CORE_LOOKUP_CHECK", "0") == "1"

    def _blocks(self, ids_by_group) -> tuple[list[KVCacheBlock], ...]:
        managers = self._coordinator.single_type_managers
        return tuple(
            [managers[g].block_pool.blocks[i] for i in ids]
            for g, ids in enumerate(ids_by_group)
        )

    def _run(self, block_hashes, max_tokens: int, per_group: bool):
        n_groups = len(self._coordinator.single_type_managers)
        if not block_hashes:
            return tuple([] for _ in range(n_groups)), (0,) * n_groups, 0, 0
        ids, hit_by_group, hit, uncached = self._lookup.find(
            b"".join(block_hashes), len(block_hashes[0]), max_tokens, per_group
        )
        return self._blocks(ids), tuple(hit_by_group), hit, uncached

    def find(self, block_hashes, max_tokens: int, python_fn=None):
        blocks, _, hit, uncached = self._run(block_hashes, max_tokens, False)
        if self._check and python_fn is not None:
            ref = python_fn()
            got = ([[b.block_id for b in g] for g in blocks], hit, uncached)
            want = ([[b.block_id for b in g] for g in ref[0]], ref[1], ref[2])
            if got != want:
                raise RuntimeError(f"kv_core lookup: core {got} vs python {want}")
        return blocks, hit, uncached

    def find_per_group(self, block_hashes, max_tokens: int, python_fn=None):
        blocks, hit_by_group, _, _ = self._run(block_hashes, max_tokens, True)
        if self._check and python_fn is not None:
            ref = python_fn()
            got = ([[b.block_id for b in g] for g in blocks], hit_by_group)
            want = ([[b.block_id for b in g] for g in ref[0]], tuple(ref[1]))
            if got != want:
                raise RuntimeError(f"kv_core per-group lookup: core {got} vs python {want}")
        return blocks, hit_by_group


def build_core_lookup(coordinator: KVCacheCoordinator) -> CoreLookup | None:
    """A core lookup for a hybrid coordinator whose attention groups are all
    full attention, sliding window or Mamba on core pools (no DCP/PCP);
    None otherwise (the Python fixed point runs)."""
    if not (kv_core_tables_requested() and kv_core_enabled()):
        return None
    from vllm._kv_core_C import HybridLookup

    kinds, pages, windows, extra_retained, eagle, retains, group_ids, pools = (
        [], [], [], [], [], [], [], []
    )
    table_kinds = {**{k: k for k in _TABLE_CLASSES}, **{v: k for k, v in _TABLE_CLASSES.items()}}
    kind_of = {FullAttentionManager: _FULL, SlidingWindowManager: _SLIDING, MambaManager: _MAMBA_ALIGN}
    for group in coordinator.attention_groups:
        # spec-split: attention_groups are PrefixLookupGroup
        # (manager_config, block_size, group_ids, use_eagle), not raw-spec
        # 4-tuples; the window lives on the SlidingWindowManager params.
        manager_cls = group.manager_cls
        ids = group.group_ids
        base = table_kinds.get(manager_cls)
        m = coordinator.single_type_managers[ids[0]]
        if (
            base is None
            or not isinstance(m.block_pool, CoreBlockPool)
            or m.dcp_world_size != 1
            or m.pcp_world_size != 1
        ):
            return None
        if (
            base is SlidingWindowManager
            and coordinator.enable_partial_hash_hits
            and not group.use_eagle
        ):
            # The core's SWA walk is block-aligned; fine-grained SWA hits (end of
            # turn resume) run SlidingWindowManager._find_fine_grained_hit in the
            # Python fixed point, which still calls the core FA/Mamba walks.
            return None
        kinds.append(kind_of[base])
        pages.append(m.block_size)
        windows.append(getattr(group.manager_config.params, "sliding_window", 0) or 0)
        # SWA walk reach includes the retained margin below the window
        # (Python oracle: SlidingWindowManager.sliding_window_reach).
        extra_retained.append(
            getattr(group.manager_config.params, "extra_retained_tokens", 0) or 0
        )
        eagle.append(bool(group.use_eagle))
        retains.append(bool(m.retains_longer_hit))
        group_ids.append(list(ids))
        pools.append(m.block_pool._core)
    lookup = HybridLookup(
        kinds,
        pages,
        windows,
        extra_retained,
        eagle,
        retains,
        group_ids,
        pools,
        len(coordinator.single_type_managers),
        coordinator.hash_block_size,
        coordinator._cache_hit_alignment_tokens,
        coordinator.enable_partial_hash_hits,
    )
    return CoreLookup(coordinator, lookup)

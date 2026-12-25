# SPDX-License-Identifier: Apache-2.0
"""S6: decode steps that change no KV state skip the per-group path.

On the prod shape ~98% of running-request steps take no page, free none and
register no prefix key (a page is 1648 tokens, a step 1-8). One C++ check
(``RequestTables.quiet``) replaces the per-group Python calls for those.
Design: progress-reports/2026-10-17-s6-quiet-decode.md.

On by default with the core tables (``VLLM_KV_CORE_QUIET=0`` turns it off);
``VLLM_KV_CORE_QUIET_CHECK=1`` still runs the full path after every quiet
verdict and raises if any KV state moved.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Mamba state the C++ tables do not see; a request holding any takes the
# full path (partial-tail re-keying at a prefill checkpoint).
_MAMBA_LOUD_ATTRS = ("_checkpoints", "_producer_partial_tail_reqs")


def kv_core_quiet_requested() -> bool:
    return os.environ.get("VLLM_KV_CORE_QUIET", "1") == "1"


def unsupported_reason(coordinator: KVCacheCoordinator) -> str | None:
    if getattr(coordinator, "_core_tables", None) is None:
        return "core tables not attached"
    for g, m in enumerate(coordinator.single_type_managers):
        if m.use_eagle:
            return f"group {g}: EAGLE (per-group cacheable tokens)"
        if m.enable_caching and not m.prefix_cacheable(m.manager_config):
            return f"group {g}: caching on a non-prefix-cacheable spec"
    return None


class QuietSteps:
    def __init__(self, coordinator: KVCacheCoordinator) -> None:
        tables = coordinator._core_tables  # type: ignore[attr-defined]
        self.coordinator = coordinator
        self.t = tables.t
        self.handles: dict[str, int] = tables.handles
        self.loud_maps = [
            getattr(m, a)
            for m in coordinator.single_type_managers
            if isinstance(m, MambaManager)
            for a in _MAMBA_LOUD_ATTRS
            if hasattr(m, a)
        ]
        # (hash block, drop-EAGLE flag) of each Mamba group's prompt tail.
        self.prompt_tails = {
            (
                m.block_pool.hash_block_size,
                m.use_eagle or m.drop_eagle_checkpoint_block,
            )
            for m in coordinator.single_type_managers
            if isinstance(m, MambaManager) and m.prefix_caching
        }
        self.check = os.environ.get("VLLM_KV_CORE_QUIET_CHECK", "0") == "1"
        self.num_quiet = 0

    def step(
        self,
        request: Request,
        num_new_tokens: int,
        num_lookahead_tokens: int,
        max_model_len: int,
    ) -> bool:
        """True if allocate_slots for this running request is a no-op."""
        rid = request.request_id
        h = self.handles.get(rid)
        if h is None:
            return False
        computed = request.num_computed_tokens
        num_prompt = request.num_prompt_tokens
        if computed < num_prompt:
            return False
        cache_tokens = self.coordinator.get_num_cacheable_tokens(
            min(computed + num_new_tokens, request.num_tokens), 0
        )
        # Mamba re-keys its prompt tail when caching lands exactly on it.
        if cache_tokens <= num_prompt:
            for hash_block, drop_eagle in self.prompt_tails:
                if cache_tokens == get_mamba_prefill_checkpoint_position(
                    num_prompt, hash_block, drop_eagle
                ):
                    return False
        for loud in self.loud_maps:
            if rid in loud:
                return False
        main = min(computed, max_model_len) + num_new_tokens
        return self.t.quiet(
            h,
            max(0, computed - request.num_in_flight_tokens),
            computed,
            min(main + num_lookahead_tokens, max_model_len),
            main,
            cache_tokens,
        )

    def skip(self, request_id: str, processed_computed_tokens: int) -> bool:
        """True if remove_skipped_blocks is a no-op in every group."""
        h = self.handles.get(request_id)
        return h is not None and self.t.skip_quiet(h, processed_computed_tokens)


def maybe_attach(coordinator: KVCacheCoordinator) -> QuietSteps | None:
    if (
        not kv_core_quiet_requested()
        or getattr(coordinator, "_core_tables", None) is None
    ):
        return None
    reason = unsupported_reason(coordinator)
    if reason is not None:
        logger.warning("kv_core quiet steps not used (%s)", reason)
        return None
    logger.info_once("kv_core: quiet decode steps skip the per-group KV path")
    return QuietSteps(coordinator)


class QuietStepError(RuntimeError):
    pass


def _sizes(obj) -> tuple:
    out = []
    for name, value in sorted(vars(obj).items()):
        if isinstance(value, (list, dict, set, tuple)):
            out.append((name, len(value)))
    return tuple(out)


def fingerprint(coordinator: KVCacheCoordinator, request_id: str) -> tuple:
    """KV state a step could move, for the check mode: every container size
    on the managers and pools, the request's tables, cached counts, block
    hashes and the pools' free counts."""
    out = []
    pools = {}
    for m in coordinator.single_type_managers:
        blocks = m.req_to_blocks.get(request_id) or []
        out.append(
            (
                _sizes(m),
                request_id in m.req_to_blocks,
                tuple((b.block_id, b.block_hash) for b in blocks),
                m.num_cached_block.get(request_id),
            )
        )
        pools[id(m.block_pool)] = m.block_pool
    for pool in pools.values():
        out.append((_sizes(pool), pool.get_num_free_blocks()))
    return tuple(out)


def verify(before: tuple, after: tuple, what: str, request_id: str) -> None:
    if before != after:
        diff = [(i, b, a) for i, (b, a) in enumerate(zip(before, after)) if b != a]
        raise QuietStepError(
            f"kv_core quiet {what} for {request_id} was not a no-op: {diff[:2]}"
        )

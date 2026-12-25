# SPDX-License-Identifier: Apache-2.0
"""TETNIC_EVICT_DEBUG=1 diagnostics for KV holding and prefix-hit loss.

Off by default. Everything here walks Python structures and is for lab runs.
"""

import os
import time
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_group_id

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.request import Request

logger = init_logger(__name__)

ENABLED = bool(os.environ.get("TETNIC_EVICT_DEBUG"))
LONG_TOKENS = 16000
_last_snapshot = 0.0


def _pools(manager: "KVCacheManager") -> dict[int, object]:
    coordinator = manager.coordinator
    pools = getattr(coordinator, "_block_pools", None)
    return dict(pools) if pools else {0: manager.block_pool}


def pool_snapshot(
    manager: "KVCacheManager",
    running_ids: set[str],
    reason: str,
    extra: str = "",
) -> None:
    """Per pool: free, free holding a hash, and used blocks split by owner."""
    coordinator = manager.coordinator
    owned_running: dict[int, set[int]] = {}
    owned_other: dict[int, set[int]] = {}
    other_reqs: set[str] = set()
    for stm in coordinator.single_type_managers:
        pid = id(stm.block_pool)
        for req_id, blocks in stm.req_to_blocks.items():
            dest = owned_running if req_id in running_ids else owned_other
            if req_id not in running_ids and blocks:
                other_reqs.add(req_id)
            ids = dest.setdefault(pid, set())
            ids.update(b.block_id for b in blocks if not b.is_null)
    parts = []
    for bid, pool in _pools(manager).items():
        free_blocks = pool.free_block_queue.get_all_free_blocks()
        free_hashed = sum(1 for b in free_blocks if b.block_hash is not None)
        total = pool.num_gpu_blocks - 1
        used = total - len(free_blocks)
        run_ids = owned_running.get(id(pool), set())
        run = len(run_ids)
        oth = len(owned_other.get(id(pool), set()) - run_ids)
        parts.append(
            f"pool{bid}: total={total} free={len(free_blocks)} "
            f"free_hashed={free_hashed} used={used} running_owned={run} "
            f"other_owned={oth} unowned_ref={used - run - oth}"
        )
    logger.warning(
        "TETNIC_POOL %s running=%d other_reqs=%d %s %s",
        reason,
        len(running_ids),
        len(other_reqs),
        " | ".join(parts),
        extra,
    )


def maybe_periodic_snapshot(
    manager: "KVCacheManager", running_ids: set[str], extra: str = ""
) -> None:
    global _last_snapshot
    now = time.monotonic()
    if now - _last_snapshot >= 2.0:
        _last_snapshot = now
        try:
            pool_snapshot(manager, running_ids, "tick", extra)
        except Exception as e:  # diagnostics must never kill the engine
            logger.warning("TETNIC_POOL snapshot failed: %r", e)


def long_lookup(
    manager: "KVCacheManager",
    request: "Request",
    local_tokens: int,
    ext_tokens: int,
) -> None:
    """Per-group GPU hit lengths vs the reconciled local hit for a long prompt."""
    if request.num_prompt_tokens < LONG_TOKENS:
        return
    try:
        _long_lookup(manager, request, local_tokens, ext_tokens)
    except Exception as e:  # diagnostics must never kill the engine
        logger.warning("TETNIC_LOOKUP failed: %r", e)


def _long_lookup(
    manager: "KVCacheManager",
    request: "Request",
    local_tokens: int,
    ext_tokens: int,
) -> None:
    coordinator = manager.coordinator
    per_group = None
    finder = getattr(coordinator, "find_longest_cache_hit_per_group", None)
    if finder is not None:
        try:
            _, per_group = finder(request.block_hashes, request.num_tokens - 1)
        except Exception as e:  # diagnostics must never break scheduling
            per_group = f"err {type(e).__name__}: {e}"
    logger.warning(
        "TETNIC_LOOKUP req=%s prompt=%d local=%d ext=%d per_group=%s",
        request.request_id[-12:],
        request.num_prompt_tokens,
        local_tokens,
        ext_tokens,
        per_group,
    )


def hashed_group_counts(pool) -> str:
    """How many free-list blocks carry a hash, per KV group."""
    counts: dict[int, int] = {}
    for b in pool.free_block_queue.get_all_free_blocks():
        if b.block_hash is not None:
            g = get_group_id(b.block_hash)
            counts[g] = counts.get(g, 0) + 1
    return str(dict(sorted(counts.items())))

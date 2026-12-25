# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_TETNIC_KV_POOLS knob state: a single source of truth.

Holds the A/B switch deciding whether KV-cache planning keeps the tetnic
independent page-class slab pools (default ``ours``) or collapses to the
upstream single-pool semantics (``upstream``). Lives in a small module that
both ``kv_cache_planning`` and ``single_type_kv_cache_manager`` import
without importing each other, which would be an import cycle (planning
already imports the managers)."""

import os

from vllm.logger import init_logger

logger = init_logger(__name__)


def _pools_forced_upstream() -> bool:
    """A/B switch: force the single-pool (upstream) path.

    ``VLLM_TETNIC_KV_POOLS=upstream`` collapses the page-class slab
    machinery to Core's one-backing probe.  Default ``ours`` keeps the
    tetnic independent-slab pools.  Read at call time so CPU tests can
    flip the knob per-subprocess without touching ``envs.py``.
    """
    mode = os.environ.get("VLLM_TETNIC_KV_POOLS", "ours")
    if mode not in ("ours", "upstream"):
        logger.warning(
            "VLLM_TETNIC_KV_POOLS=%r is not 'ours' or 'upstream'; "
            "defaulting to 'ours'.",
            mode,
        )
        return False
    return mode == "upstream"

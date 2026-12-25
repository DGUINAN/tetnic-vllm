# SPDX-License-Identifier: Apache-2.0
"""tetnic: upstream tests/v1/core tests that read Python-pool internals.

Under the C++ KV core (VLLM_KV_CORE=1, tables VLLM_KV_CORE_TABLES=1) these tests
check Python data structures the core does not have (the free-list linked list,
the hash map's dict, a live per-request list), not behaviour. Policy
(memory/feedback_core_tests_policy.md, progress-reports/CORE-TEST-COVERAGE.md):
never edit an upstream test to pass and never add Python-shaped internals to the
core; skip them under the core with the reason below. They still run against
the Python pool (core off), and every entry here has its intent mapped to
core-side coverage in CORE-TEST-COVERAGE.md. Re-check this list on every
upstream pull.
"""

import os

import pytest

# node id (relative to tests/v1/core) -> why it needs the Python pool
NEEDS_PYTHON_POOL = {
    "test_prefix_caching.py::test_prefill": "reads free_block_queue.fake_free_list_head",
    "test_prefix_caching.py::test_prefill_hybrid_model": "reads the block-hash map's _cache dict",
    "test_prefix_caching.py::test_prefill_hybrid_model_eagle": "reads the block-hash map's _cache dict",
    "test_prefix_caching.py::test_cache_hit_local_and_external":
        "reads free_block_queue.fake_free_list_head",
    "test_prefix_caching.py::test_cache_hit_local_and_external_three_groups":
        "reads free_block_queue.fake_free_list_head",
    "test_prefix_caching.py::test_cache_hit_local_and_external_three_groups_preempt_and_reallocate":
        "reads free_block_queue.fake_free_list_head",
    "test_prefix_caching.py::test_cache_hit_local_and_external_two_groups_preempt_and_reallocate":
        "reads free_block_queue.fake_free_list_head",
}

# Same, but only under the C++ request tables (VLLM_KV_CORE_TABLES=1).
NEEDS_PYTHON_TABLES = {
    "prefix_cache/test_partial_prefix_cache_hits.py::"
    "test_retention_snapshots_handed_off_with_exact_block_ids":
        "holds req_to_blocks[rid] across allocate_slots and expects the live list "
        "to grow; the core returns a snapshot (covered by "
        "test_tetnic_core_snapshot_handoff.py)",
    "prefix_cache/test_partial_prefix_cache_hits.py::"
    "test_snapshot_handoff_dense_default_retention":
        "holds req_to_blocks[rid] across allocate_slots and expects the live list "
        "to grow; the core returns a snapshot (covered by "
        "test_tetnic_core_snapshot_handoff.py)",
}


# Only under the S1a shadow check (VLLM_KV_CORE_CHECK=1): the test builds blocks or
# hash keys outside BlockPool, which the shadow cannot mirror (it replays pool
# calls only). They pass under the core without the check (2026-10-26).
NEEDS_NO_SHADOW = {
    "test_prefix_caching.py::test_cache_blocks":
        "caches KVCacheBlock(block_id=...) objects made outside the pool",
    "test_prefix_caching.py::test_cache_blocks_multi_group":
        "caches KVCacheBlock(block_id=...) objects made outside the pool",
    "test_prefix_caching.py::test_maybe_evict_cached_block":
        "sets block hashes on blocks directly, not through cache_full_blocks",
    "test_deferred_block_free.py::test_cow_retentions_deferred_until_copy_step_processed":
        "takes CoW endpoints from block_pool.get_new_blocks, outside the manager",
    "test_scheduler.py::test_hybrid_fa_deeper_hit_respects_connector_lookup_policy":
        "evicts mamba states with block_pool.evict_blocks, outside the manager",
}


def _key(item) -> str:
    path = os.path.relpath(str(item.fspath), os.path.dirname(__file__))
    return f"{path}::{item.originalname or item.name}"


def pytest_collection_modifyitems(config, items):
    core = os.environ.get("VLLM_KV_CORE") == "1"
    tables = core and os.environ.get("VLLM_KV_CORE_TABLES") == "1"
    shadow = os.environ.get("VLLM_KV_CORE_CHECK") == "1"
    if not (core or shadow):
        return
    for item in items:
        key = _key(item)
        why = (
            (core and NEEDS_PYTHON_POOL.get(key))
            or (tables and NEEDS_PYTHON_TABLES.get(key))
            or (shadow and NEEDS_NO_SHADOW.get(key))
        )
        if why:
            item.add_marker(pytest.mark.skip(reason=f"needs the Python KV pool: {why}"))

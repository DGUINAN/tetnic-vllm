# SPDX-License-Identifier: Apache-2.0
"""tetnic coverage for two upstream retention-snapshot tests that are skipped
under the C++ request tables (see conftest.NEEDS_PYTHON_TABLES).

Same scenarios and assertions as
prefix_cache/test_partial_prefix_cache_hits.py::
test_retention_snapshots_handed_off_with_exact_block_ids and
::test_snapshot_handoff_dense_default_retention, except the request's mamba
block list is fetched again after each allocate_slots instead of being held:
the C++ tables return a snapshot, the Python manager a live list. The intent
(each retained mamba boundary state is handed to the connector with its exact
block id) is checked identically on both backends; run this file with the core
on and off.
"""

import pytest

from tests.v1.core.prefix_cache.test_partial_prefix_cache_hits import (
    _snapshot_offload_kv_cache_config,
    drain_boundary_state_offloads,
)
from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


def _mamba_blocks(manager, rid: str):
    return manager.coordinator.single_type_managers[1].req_to_blocks[rid]


def _run(retention: int | None):
    hash_block_size, block_size = 2, 4
    manager = make_kv_cache_manager(
        kv_cache_config=_snapshot_offload_kv_cache_config(hash_block_size, block_size),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    if retention is not None:
        manager.coordinator.retention_interval = retention
    else:
        assert manager.coordinator.retention_interval is None
    req0 = make_request("0", [0] * 16, hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 8, num_computed, computed_blocks) is not None
    ((group_id, block_id, boundary),) = drain_boundary_state_offloads(manager)["0"]
    assert group_id == 1
    assert boundary == 2 * block_size
    assert block_id == _mamba_blocks(manager, "0")[1].block_id

    req0.num_computed_tokens = 8
    manager.new_step_starts()
    assert manager.allocate_slots(req0, 8) is not None
    ((group_id, block_id2, boundary2),) = drain_boundary_state_offloads(manager)["0"]
    assert group_id == 1
    assert boundary2 == 4 * block_size
    assert block_id2 == _mamba_blocks(manager, "0")[3].block_id


def test_retention_snapshots_exact_block_ids_refetched():
    _run(retention=2 * 4)


def test_snapshot_handoff_dense_default_retention_refetched():
    _run(retention=None)

# SPDX-License-Identifier: Apache-2.0
"""tetnic: upstream simple_kv_offload tests that read the Python scheduler's
internals instead of behaviour.

Our host tier keeps load/store state in the C++ transfer table, so the Python
dicts these tests peek at (``_reqs_to_load``) do not exist. Policy
(memory/feedback_core_tests_policy.md, progress-reports/CORE-TEST-COVERAGE.md):
never edit an upstream test to pass and never add Python-shaped internals to the
native layer; skip with the reason below and map the intent to our own test.
Re-check this list on every upstream pull.
"""

import os

import pytest

# node id (relative to this directory) -> (why, tetnic test covering the intent)
NEEDS_PYTHON_LOAD_STATE = {
    "test_scheduler.py::test_reset_releases_pending_cpu_hits": (
        "asserts the Python-only _reqs_to_load dict is empty",
        "test_tetnic_reset_pending_hits.py::test_reset_releases_pending_cpu_hits",
    ),
}


def pytest_collection_modifyitems(config, items):
    here = os.path.dirname(__file__)
    for item in items:
        key = f"{os.path.relpath(str(item.fspath), here)}::{item.originalname or item.name}"
        entry = NEEDS_PYTHON_LOAD_STATE.get(key)
        if entry:
            why, covered_by = entry
            item.add_marker(
                pytest.mark.skip(reason=f"{why} (covered by {covered_by})")
            )

def _free_hugepages(page: int) -> int:
    path = f"/sys/kernel/mm/hugepages/hugepages-{page >> 10}kB/free_hugepages"
    try:
        with open(path) as f:
            return int(f.read())
    except OSError:
        return -1


@pytest.fixture
def free_hugepages():
    """Free pages in the host's HugeTLB pool of a size; -1 if it has none."""
    return _free_hugepages


@pytest.fixture
def hugepage_with_free():
    """Return a HugeTLB page size with at least `n` free pages, else skip."""

    def pick(n: int) -> int:
        pages = [p for p in (2 << 20, 1 << 30) if _free_hugepages(p) >= n]
        if not pages:
            pytest.skip(f"needs {n} free hugepages of some size")
        return pages[0]

    return pick

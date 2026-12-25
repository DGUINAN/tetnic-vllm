# SPDX-License-Identifier: Apache-2.0
"""tetnic: intent of upstream #59862 against our transfer-table host tier.

Upstream's test_reset_releases_pending_cpu_hits also asserts the Python-only
``_reqs_to_load`` dict is empty; that assertion is internals, not behaviour, so
that test is skipped here (see conftest.py). This keeps every behavioural
assertion: a lookup awaiting GPU allocation pins CPU blocks, reset() releases
the pins and clears the pending hit, and a second lookup finds nothing.
"""

import pytest

from .test_scheduler import (
    BLOCK_SIZE,
    _allocate_gpu_blocks,
    make_request,
    make_scheduler,
)


@pytest.mark.parametrize("num_groups", [1, 2])
@pytest.mark.parametrize("lazy", [False, True])
def test_reset_releases_pending_cpu_hits(num_groups: int, lazy: bool) -> None:
    sched = make_scheduler(num_groups=num_groups, lazy=lazy).scheduler
    req = make_request(num_blocks=2)
    cpu_blocks = []
    for group_id in range(num_groups):
        cpu_blocks.extend(
            _allocate_gpu_blocks(sched.cpu_block_pool, req, 2, group_id=group_id)
        )
    sched.cpu_block_pool.free_blocks(cpu_blocks)

    assert sched.get_num_new_matched_tokens(req, 0) == (2 * BLOCK_SIZE, True)
    assert all(block.ref_cnt == 1 for block in cpu_blocks)

    assert sched.reset()
    assert all(block.ref_cnt == 0 for block in cpu_blocks)
    assert not sched._pending_cpu_hits
    assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
    assert sched.reset()

# SPDX-License-Identifier: Apache-2.0
"""The door's seat count: what a member asks before a session forks itself."""
import asyncio
from types import SimpleNamespace

import pytest

from vllm.entrypoints import tetnic_ipc


@pytest.mark.parametrize(
    ("held", "running", "waiting", "free"),
    [(0, 0, 0, 4), (3, 3, 0, 1), (4, 4, 0, 0), (6, 4, 2, 0)],
)
def test_seats(held, running, waiting, free):
    sent = []

    class Door:
        handle = tetnic_ipc.TetnicIpcServer.handle
        engine = SimpleNamespace(
            vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4)),
            output_processor=SimpleNamespace(get_num_unfinished_requests=lambda: held),
        )

        async def send(self, client, msg):
            sent.append(msg)

    asyncio.run(Door().handle((b"c",), {"op": "seats", "id": "s1"}))
    assert sent == [{"type": "seats", "id": "s1", "seats": 4, "running": running, "waiting": waiting, "free": free}]

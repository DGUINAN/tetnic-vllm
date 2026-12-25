# SPDX-License-Identifier: Apache-2.0
"""gitea #188: prefill progress frames on the tetnic IPC door, and the engine utility behind them."""
import asyncio
from types import SimpleNamespace

from vllm.entrypoints import tetnic_ipc
from vllm.v1.engine.core import EngineCore


def test_prefill_progress_utility_reports_computed_prompt_and_cached():
    reqs = {
        "a-1": SimpleNamespace(num_computed_tokens=2176, num_prompt_tokens=9000, num_cached_tokens=1088),
        "b-2": SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=50, num_cached_tokens=-1),
        "c-3": SimpleNamespace(num_computed_tokens=5, num_prompt_tokens=5),
    }
    fake = SimpleNamespace(scheduler=SimpleNamespace(requests=reqs))
    assert EngineCore.tetnic_prefill_progress(fake) == {
        "a-1": [2176, 9000, 1088], "b-2": [0, 50, -1], "c-3": [5, 5, -1]}


class _Door:
    _progress = tetnic_ipc.TetnicIpcServer._progress

    def __init__(self, tables):
        self.sent, self._tables = [], list(tables)
        self.cfg = {"progress_s": 0.01}

        async def util(name):
            assert name == "tetnic_prefill_progress"
            return self._tables.pop(0) if len(self._tables) > 1 else self._tables[0]

        self.engine = SimpleNamespace(engine_core=SimpleNamespace(call_utility_async=util))

    async def send(self, client, msg):
        self.sent.append(msg)


def _run(door, stop_after):
    async def main():
        content = asyncio.Event()
        task = asyncio.create_task(door._progress(b"c", "chat-1", "tetnic-ipc-x", 9000, 0.0, content))
        await asyncio.sleep(stop_after)
        content.set()
        await asyncio.wait_for(task, 1)
    asyncio.run(main())


def test_progress_frames_follow_computed_and_stop_at_content():
    door = _Door([{"tetnic-ipc-x-ab": [1088, 9000, 0]}, {"tetnic-ipc-x-ab": [2176, 9000, 0]},
                  {"tetnic-ipc-x-ab": [2176, 9000, 0]}])
    _run(door, 0.2)
    computed = [m["computed"] for m in door.sent]
    assert computed[:2] == [1088, 2176]
    assert computed.count(2176) == 1  # unchanged and under PROGRESS_RESEND_S: not resent
    assert all(m["type"] == "progress" and m["id"] == "chat-1" and m["prompt"] == 9000 for m in door.sent)


def test_unchanged_progress_is_resent_so_a_stall_stays_visible(monkeypatch):
    monkeypatch.setattr(tetnic_ipc, "PROGRESS_RESEND_S", 0.03)
    door = _Door([{"tetnic-ipc-x-ab": [1088, 9000, 0]}])
    _run(door, 0.2)
    assert len(door.sent) >= 3 and {m["computed"] for m in door.sent} == {1088}


def test_unknown_request_reports_minus_one_and_utility_failure_stops_quietly():
    door = _Door([{"other-1": [5, 5, -1]}])
    _run(door, 0.05)
    assert door.sent and door.sent[0]["computed"] == -1

    broken = _Door([{}])

    async def boom(name):
        raise RuntimeError("engine busy")
    broken.engine.engine_core.call_utility_async = boom
    _run(broken, 0.05)
    assert broken.sent == []

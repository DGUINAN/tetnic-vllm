# SPDX-License-Identifier: Apache-2.0
"""A silent chat: the door says whether it still knows it, so a chat lost in an engine restart is noticed."""
import asyncio
from types import SimpleNamespace

from vllm.entrypoints import tetnic_ipc


def test_running_is_true_from_the_chat_message_to_its_last_frame():
    sent = []
    go = asyncio.Event()

    async def generate(prompt, sampling, request_id):
        await go.wait()
        yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7], text="x", finish_reason="stop")], finished=True)

    class Door(tetnic_ipc.TetnicIpcServer):
        def __init__(self):
            self.engine = SimpleNamespace(model_config=SimpleNamespace(max_model_len=100), generate=generate)
            self.cfg = {"default_max_tokens": 0, "progress_s": 0}
            self.draining, self.dialect, self.spans = False, None, None
            self.running, self.keys = {}, {}

        def _prompt_ids(self, req):
            return [1, 2, 3]

        def _ends_in_think(self, ids):
            return False

        async def send(self, client, msg):
            sent.append(msg)

    async def play():
        door = Door()
        ask = lambda client, n: door.handle((client,), {"op": "running", "id": n, "chat": "chat-1"})  # noqa: E731
        await ask(b"me", "before")
        chat = asyncio.create_task(door.handle((b"me",), {"op": "chat", "id": "chat-1", "messages": []}))
        # The question is handled after the chat message that was sent before it.
        await asyncio.create_task(ask(b"me", "during"))
        await ask(b"other", "elsewhere")
        go.set()
        await chat
        await ask(b"me", "after")

    asyncio.run(play())
    answers = {m["id"]: m["running"] for m in sent if m["type"] == "running"}
    assert answers == {"before": False, "during": True, "elsewhere": False, "after": False}
    kinds = [m["type"] if m["type"] != "running" else m["id"] for m in sent]
    assert kinds.index("done") < kinds.index("after")

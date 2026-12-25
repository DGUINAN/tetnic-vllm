# SPDX-License-Identifier: Apache-2.0
"""gitea #188 D1: a chat whose client disconnects is aborted in the engine (real ZMQ sockets, stub engine).

Also the default output cap (VLLM_TETNIC_IPC_DEFAULT_MAX_TOKENS).
"""
import asyncio
import socket
from types import SimpleNamespace

import msgspec
import pytest
import zmq
import zmq.asyncio

from vllm.entrypoints import tetnic_ipc


class _Tok:
    unk_token_id = None
    eos_token_id = 0

    def convert_tokens_to_ids(self, s):
        return {"<think>": 1, "</think>": 2}.get(s, 3)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
        return [5, 6, 7]

    def encode(self, text, add_special_tokens=False):
        return [5]


def _out(ids, finished=False, reason=None):
    return SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids, text="x" * len(ids), finish_reason=reason)],
                           finished=finished, num_cached_tokens=0)


class _Engine:
    """Stub engine client: a prefill of `prefill_s`, then `n` tokens `step_s` apart; abort ends the stream."""

    def __init__(self, n=400, step_s=0.02, prefill_s=0.0):
        self.n, self.step_s, self.prefill_s = n, step_s, prefill_s
        self.aborted, self.sp, self.eng_id, self.closed = [], None, None, False
        self.model_config = SimpleNamespace(max_model_len=1000, served_model_name="stub",
                                            hf_config=SimpleNamespace(model_type="stub"))
        self.engine_core = SimpleNamespace(call_utility_async=self._util)

    def get_tokenizer(self):
        return _Tok()

    async def _util(self, name, *args):
        assert name == "tetnic_prefill_progress"
        return {self.eng_id + "-0": [10, 3, 0]} if self.eng_id else {}

    async def abort(self, eng_id):
        self.aborted.append(eng_id)

    async def generate(self, prompt, sp, eng_id):
        self.sp, self.eng_id = sp, eng_id
        try:
            t = 0.0
            while t < self.prefill_s:
                if eng_id in self.aborted:
                    yield _out([], True, "abort")
                    return
                await asyncio.sleep(0.01)
                t += 0.01
            for i in range(self.n):
                if eng_id in self.aborted:
                    yield _out([], True, "abort")
                    return
                await asyncio.sleep(self.step_s)
                yield _out([i])
            yield _out([], True, "length")
        finally:
            self.closed = True


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


async def _session(engine, chat, read_frames, wait_s=3.0):
    """Start a door, send one chat, read `read_frames` frames, then disconnect the client. Returns frames read."""
    port = _port()
    door = tetnic_ipc.TetnicIpcServer(engine, "127.0.0.1", port)
    serve = asyncio.create_task(door.serve())
    ctx = zmq.asyncio.Context()
    cli = ctx.socket(zmq.DEALER)
    cli.connect(f"tcp://127.0.0.1:{port}")
    enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
    await cli.send(enc.encode(chat))
    frames = []
    for _ in range(read_frames):
        frames.append(dec.decode(await asyncio.wait_for(cli.recv(), 3)))
    cli.close(linger=0)
    t = 0.0
    while not engine.aborted and t < wait_s:
        await asyncio.sleep(0.05)
        t += 0.05
    await asyncio.sleep(0.2)
    serve.cancel()
    door.sock.close(linger=0)
    ctx.term()
    return door, frames


CHAT = {"op": "chat", "id": "c1", "messages": [{"role": "user", "content": "hi"}], "sampling": {"max_tokens": 300}}


def test_client_gone_during_decode_aborts_engine_request(monkeypatch):
    monkeypatch.setattr(tetnic_ipc, "ABORT_ON_DISCONNECT", True)
    eng = _Engine()
    door, frames = asyncio.run(_session(eng, CHAT, read_frames=3))  # start + 2 deltas
    assert frames[0]["type"] == "start" and frames[1]["type"] == "delta"
    assert eng.aborted == [eng.eng_id]
    assert eng.closed  # the engine stream was closed, not left suspended
    assert door.running == {}


def test_client_gone_during_prefill_aborts_at_next_progress_frame(monkeypatch):
    monkeypatch.setattr(tetnic_ipc, "ABORT_ON_DISCONNECT", True)
    monkeypatch.setattr(tetnic_ipc, "PROGRESS_S", 0.05)
    monkeypatch.setattr(tetnic_ipc, "PROGRESS_RESEND_S", 0.05)
    eng = _Engine(prefill_s=5.0)
    door, frames = asyncio.run(_session(eng, CHAT, read_frames=2))  # start + 1 progress
    assert [f["type"] for f in frames] == ["start", "progress"]
    assert eng.aborted == [eng.eng_id]
    assert door.running == {}


def test_knob_off_keeps_old_behaviour_no_abort(monkeypatch):
    monkeypatch.setattr(tetnic_ipc, "ABORT_ON_DISCONNECT", False)
    eng = _Engine(n=40)
    door, _ = asyncio.run(_session(eng, CHAT, read_frames=2, wait_s=1.5))
    assert eng.aborted == []  # frames to the gone client were dropped silently, as before


_ABSENT = object()


@pytest.mark.parametrize("sent,default,expect,flag", [
    (None, 0, 997, False),     # "max_tokens": null, knob off: all the room left (1000 - 3 prompt tokens)
    (None, 64, 64, True),      # "max_tokens": null: the default applies
    (None, 5000, 997, True),   # the default is still clamped to the room
    (300, 64, 300, False),     # an explicit max_tokens is never touched
    (_ABSENT, 64, 16, False),  # key absent: SamplingParams' own default (16) applies, as before; not ours to change
])
def test_default_max_tokens(monkeypatch, sent, default, expect, flag):
    monkeypatch.setattr(tetnic_ipc, "DEFAULT_MAX_TOKENS", default)
    chat = dict(CHAT, sampling={} if sent is _ABSENT else {"max_tokens": sent})
    eng = _Engine(n=1, step_s=0.0)
    _, frames = asyncio.run(_session(eng, chat, read_frames=1, wait_s=0.3))
    assert frames[0]["max_tokens"] == expect == eng.sp.max_tokens
    assert frames[0]["max_tokens_defaulted"] is flag


async def _abort_unknown(engine):
    port = _port()
    door = tetnic_ipc.TetnicIpcServer(engine, "127.0.0.1", port)
    serve = asyncio.create_task(door.serve())
    ctx = zmq.asyncio.Context()
    cli = ctx.socket(zmq.DEALER)
    cli.connect(f"tcp://127.0.0.1:{port}")
    enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
    await cli.send(enc.encode({"op": "abort", "id": "never-ran"}))
    reply = dec.decode(await asyncio.wait_for(cli.recv(), 3))
    cli.close(linger=0)
    serve.cancel()
    door.sock.close(linger=0)
    ctx.term()
    return reply


def test_abort_of_unknown_id_is_answered_not_dropped():
    eng = _Engine()
    reply = asyncio.run(_abort_unknown(eng))
    assert reply["type"] == "error" and reply["code"] == "not_found" and reply["id"] == "never-ran"
    assert eng.aborted == []


def test_chat_without_max_tokens_key_is_logged(monkeypatch):
    seen = []
    monkeypatch.setattr(tetnic_ipc.logger, "warning", lambda msg, *a: seen.append(msg % a))
    chat = dict(CHAT, sampling={})
    eng = _Engine(n=1, step_s=0.0)
    asyncio.run(_session(eng, chat, read_frames=1, wait_s=0.3))
    assert any("sent no max_tokens" in s and "default 16" in s for s in seen), seen

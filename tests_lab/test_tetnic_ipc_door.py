import asyncio, importlib.util, sys, types
import msgspec, zmq, zmq.asyncio
import os, socket


def _load_door():
    """The door module: the file given on the command line (script mode), else the in-tree one (pytest)."""
    path = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "vllm", "entrypoints", "tetnic_ipc.py")
    spec = importlib.util.spec_from_file_location("door", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


door = _load_door()
from vllm.v1.engine.exceptions import EngineDeadError

class Tok:
    eos_token_id = 0; unk_token_id = None
    def convert_tokens_to_ids(self, s): return {"<think>": 5, "</think>": 6}[s]
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, **kw):
        if msgs and msgs[0]["role"] != "system" and any(m["role"] == "system" for m in msgs):
            import jinja2; raise jinja2.TemplateError("System message must be at the beginning.")
        return [1] * (10 * len(msgs)) + ([9] if add_generation_prompt else [])
    def encode(self, t, add_special_tokens=False): return [2] * len(t.split())

class Eng:
    model_config = types.SimpleNamespace(served_model_name="m", max_model_len=100)
    dead = False
    def get_tokenizer(self): return Tok()
    async def abort(self, i): self.aborted = i
    async def generate(self, p, sp, i):
        if self.dead: raise EngineDeadError()
        for k in range(3):
            await asyncio.sleep(0.2)
            fin = k == 2
            yield types.SimpleNamespace(finished=fin, num_cached_tokens=4,
                outputs=[types.SimpleNamespace(token_ids=[7], text="x", finish_reason="stop" if fin else None)])

async def main():
    port = _free_port()
    eng = Eng(); srv = door.TetnicIpcServer(eng, "127.0.0.1", port); task = asyncio.create_task(srv.serve())
    enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
    ctx = zmq.asyncio.Context.instance()
    def cli():
        s = ctx.socket(zmq.DEALER); s.connect(f"tcp://127.0.0.1:{port}"); return s
    a, b = cli(), cli()
    async def recv(s, n=1):
        return [dec.decode((await asyncio.wait_for(s.recv_multipart(), 5))[0]) for _ in range(n)]
    msgs = [{"role": "user", "content": "hi"}]
    res = {}
    await a.send(enc.encode({"op": "tokenize", "id": "t1", "messages": msgs})); res["tok"] = (await recv(a))[0]
    await a.send(enc.encode({"op": "tokenize", "id": "t2", "text": "a b c", "count_only": True})); res["tok_text"] = (await recv(a))[0]
    await a.send(enc.encode({"op": "tokenize", "id": "t3"})); res["tok_bad"] = (await recv(a))[0]
    await a.send(enc.encode({"op": "chat", "id": "c1", "messages": msgs, "idempotency_key": "K"}))
    await asyncio.sleep(0.05)
    await a.send(enc.encode({"op": "chat", "id": "c1", "messages": msgs}))
    await b.send(enc.encode({"op": "chat", "id": "z", "messages": msgs, "idempotency_key": "K"}))
    res["dup_key"] = (await recv(b))[0]
    got = await recv(a, 6)   # start, dup error, 3 delta, done (order: error comes early)
    res["dup_id"] = [g for g in got if g["type"] == "error"][0]
    res["done"] = [g for g in got if g["type"] == "done"][0]
    await b.send(enc.encode({"op": "chat", "id": "z2", "messages": msgs, "idempotency_key": "K"}))  # key freed
    res["key_reuse"] = [g["type"] for g in await recv(b, 5)]
    await a.send(enc.encode({"op": "chat", "id": "c2", "messages": [{"role": "user", "content": "u"}, {"role": "system", "content": "s"}]})); res["tmpl"] = (await recv(a))[0]
    await a.send(enc.encode({"op": "chat", "id": "c3", "messages": msgs * 20})); res["long"] = (await recv(a))[0]
    await a.send(enc.encode({"op": "utility", "id": "u", "method": "shutdown"})); res["forb"] = (await recv(a))[0]
    await a.send(enc.encode({"op": "nope", "id": "n"})); res["unk"] = (await recv(a))[0]
    await a.send(b"\xc1"); res["frame"] = (await recv(a))[0]
    eng.dead = True
    await a.send(enc.encode({"op": "chat", "id": "d", "messages": msgs})); r = await recv(a, 2); res["dead"] = r[1]
    for k, v in res.items(): print(f"{k:10s} {v}")
    exp = {"tok": ("tokens", None), "tok_text": ("tokens", None), "tok_bad": ("error", "bad_request"), "dup_key": ("error", "duplicate"),
           "dup_id": ("error", "duplicate"), "tmpl": ("error", "bad_request"), "long": ("error", "bad_request"), "forb": ("error", "forbidden"),
           "unk": ("error", "bad_request"), "frame": ("error", "bad_request"), "dead": ("error", "engine_gone")}
    bad = [k for k, (t, c) in exp.items() if res[k]["type"] != t or res[k].get("code") != c]
    assert res["tok"]["count"] == 11 and res["tok"]["token_ids"] == [1]*10 + [9], res["tok"]
    assert res["tok_text"] == {"type": "tokens", "id": "t2", "count": 3, "token_ids": None}
    assert res["done"]["cached_tokens"] == 4 and res["done"]["completion_tokens"] == 3
    assert res["key_reuse"] == ["start", "delta", "delta", "delta", "done"], res["key_reuse"]
    print("FAIL" if bad else "ALL PASS", bad)
    task.cancel(); a.close(linger=0); b.close(linger=0); srv.sock.close(linger=0)
    assert not bad, bad


def test_door_ops_errors_and_duplicates():
    asyncio.run(main())


if __name__ == "__main__":
    test_door_ops_errors_and_duplicates()

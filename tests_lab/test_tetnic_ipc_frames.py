# tetnic 2026-11-09: one message with an extra frame (REQ-style empty delimiter) must not kill the IPC door.
# Run: python -I tests_lab/test_tetnic_ipc_frames.py vllm/entrypoints/tetnic_ipc.py, or pytest (asserts:
# serve task still running, the REQ-style message answered, info before and after).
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
class Tok:
    eos_token_id = 0
    def convert_tokens_to_ids(self, s): return {"<think>": 5, "</think>": 6}[s]
class Eng:
    model_config = types.SimpleNamespace(served_model_name="m", max_model_len=100)
    def get_tokenizer(self): return Tok()
async def main():
    port = _free_port()
    srv = door.TetnicIpcServer(Eng(), "127.0.0.1", port); task = asyncio.create_task(srv.serve())
    enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
    s = zmq.asyncio.Context.instance().socket(zmq.DEALER); s.connect(f"tcp://127.0.0.1:{port}")
    res = {}
    async def info(tag):
        await s.send(enc.encode({"op": "info", "id": tag}))
        try: res[tag] = dec.decode((await asyncio.wait_for(s.recv_multipart(), 3))[0])["type"]
        except asyncio.TimeoutError: res[tag] = "TIMEOUT"
        print(tag, res[tag])
    await info("before")
    await s.send_multipart([b"", enc.encode({"op": "info", "id": "req-style"})])   # REQ-style empty delimiter
    await asyncio.sleep(0.5)
    res["serve_done"] = task.done()
    print("serve task done:", task.done(), repr(task.exception()) if task.done() else "")
    try: res["req-style"] = dec.decode((await asyncio.wait_for(s.recv_multipart(), 3))[-1])["type"]
    except asyncio.TimeoutError: res["req-style"] = "none"
    print("req-style reply:", res["req-style"])
    await info("after")
    task.cancel(); s.close(linger=0); srv.sock.close(linger=0)
    return res


def test_extra_frame_does_not_kill_the_door():
    res = asyncio.run(main())
    assert res == {"before": "info", "serve_done": False, "req-style": "info", "after": "info"}, res


if __name__ == "__main__":
    test_extra_frame_does_not_kill_the_door()
    print("ALL PASS")

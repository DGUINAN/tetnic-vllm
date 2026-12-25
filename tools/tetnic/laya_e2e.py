"""End-to-end Laya round test through the tetnic IPC door (ZMQ DEALER + msgpack) against a running lab server.
Usage: laya_e2e.py <http_port> <ipc_port> <mode: probe | absent>"""
import json
import sys
import threading
import time
import urllib.request
import uuid

import msgspec
import zmq

HTTP, IPC, MODE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
fails = []


def ipc(req, timeout=60):
    s = zmq.Context.instance().socket(zmq.DEALER)
    s.connect(f"tcp://127.0.0.1:{IPC}")
    req = dict(req, id=uuid.uuid4().hex[:8])
    s.send(enc.encode(req))
    if not s.poll(timeout * 1000):
        s.close(0)
        return {"type": "timeout"}
    out = dec.decode(s.recv())
    s.close(0)
    return out


def check(name, cond, detail):
    print(("PASS " if cond else "FAIL ") + name + ": " + json.dumps(detail, default=str)[:300], flush=True)
    if not cond:
        fails.append(name)


GOOD = {"op": "laya_decide", "context_state": "pick the safest tool", "choices": ["read_file", "write_file", "rm"]}

caps = ipc({"op": "laya_capabilities"})
if MODE == "absent":
    check("capabilities model false", caps.get("model") is False and caps.get("runner") is None, caps)
    r = ipc(GOOD)
    check("decide -> model_absent", r.get("type") == "error" and r.get("code") == "model_absent", r)
    print("FAILS:", fails or "none")
    sys.exit(0)

check("capabilities (probe, reserve warmed)", caps.get("model") is False and caps.get("runner") == "ProbeRunner"
      and caps.get("max_choices") == 20 and caps.get("reserved_mib", 0) > 0, caps)
r = ipc(dict(GOOD, choices=[str(i) for i in range(21)]))
check("21 choices -> bad_request", r.get("code") == "bad_request", r)
r = ipc(dict(GOOD, probe_vram_mib=16, probe_ms=5000))
check("too_slow", r.get("code") == "too_slow", r)
r = ipc(dict(GOOD, probe_vram_mib=512, probe_ms=20))
check("probe round 512 MiB (reserve)", r.get("type") == "laya" and r.get("reserved") is True and r.get("lent_mib") == 0
      and r.get("result") is None and r.get("model") is False and not r.get("over_ceiling"),
      {k: r.get(k) for k in ("pause_ms", "phases_ms", "max_pause_ms", "lent_mib", "reserved", "backend", "code", "message")})
r = ipc(dict(GOOD, probe_vram_mib=1536, probe_ms=20))
check("probe round 1536 MiB (reserve)", r.get("type") == "laya" and r.get("reserved") is True and r.get("lent_mib") == 0,
      {k: r.get(k) for k in ("pause_ms", "phases_ms", "max_pause_ms", "lent_mib", "reserved", "code", "message")})

# busy: two rounds at once
res = [None, None]
ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, ipc(dict(GOOD, probe_vram_mib=64, probe_ms=150))))
      for i in range(2)]
[t.start() for t in ts]
[t.join() for t in ts]
codes = sorted(x.get("type") if x.get("type") != "error" else x.get("code") for x in res)
check("two at once -> one laya, one busy", codes == ["busy", "laya"], codes)


def decode(interrupt_at=None):
    body = {"model": "qwen3.8-flash-next-tetnic", "messages": [{"role": "user", "content":
            "Write a long, detailed story about a lighthouse keeper and a storm."}], "max_tokens": 400,
            "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{HTTP}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text, n, fired, rounds = [], 0, False, []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if ch:
                text.append(ch)
                n += 1
                if interrupt_at and not fired and n >= interrupt_at:
                    fired = True
                    th = threading.Thread(target=lambda: rounds.append(ipc(dict(GOOD, probe_vram_mib=1536,
                                                                                 probe_ms=20))))
                    th.start()
    if fired:
        th.join()
    return "".join(text), rounds


# control first: two decodes with no round must match, else the setup is not deterministic (on Flash-Next the expert
# cache swaps by decode history - run this test with VLLM_STRATA_CACHE_SWAPS=0) and equality below means nothing
ref, _ = decode()
ref2, _ = decode()
i = next((i for i, (a, b) in enumerate(zip(ref, ref2)) if a != b), None)
check("control: two decodes without a round identical", ref == ref2, {"chars": len(ref), "first_diff": i})
mid, rounds = decode(interrupt_at=120)
r0 = rounds[0] if rounds else {}
check("round during a decode", r0.get("type") == "laya" and r0.get("reserved") is True,
      {k: r0.get(k) for k in ("pause_ms", "lent_mib", "reserved", "code", "message")})
i = next((i for i, (a, b) in enumerate(zip(ref, mid)) if a != b), None)
check("decode identical with a round in the middle", ref == mid,
      {"chars": len(ref), "first_diff": i, "ref": ref[i - 20:i + 40] if i else "", "mid": mid[i - 20:i + 40] if i else ""})
after, _ = decode()
check("decode after rounds identical", after == ref, {"chars": len(after)})
print("FAILS:", fails or "none")

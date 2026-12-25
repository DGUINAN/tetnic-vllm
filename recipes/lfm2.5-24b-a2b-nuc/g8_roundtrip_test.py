"""G8 round trip on the nuc: extract the KV of a hybrid model's cached prefix, wipe the cache, insert it, and check the
engine hits it and decodes byte-identically to a cold run and to a natural cache hit."""
import json, sys, time, urllib.request, zmq, msgspec

enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
M = "LFM2.5-24B-A2B-Q4_0-tetnic"
NTOK = int(sys.argv[1]) if len(sys.argv) > 1 else 96


def post(path, body):
    req = urllib.request.Request("http://localhost:8111" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


ctx = zmq.Context(); s = ctx.socket(zmq.DEALER); s.connect("tcp://127.0.0.1:8112")


def util(method, *args):
    s.send(enc.encode({"op": "utility", "id": "u" + method, "method": method, "args": list(args)}))
    while True:
        r = dec.decode(s.recv())
        if r["type"] in ("result", "error"):
            return r


def chat(msgs):
    t0 = time.time()
    r = post("/v1/chat/completions", {"model": M, "messages": msgs, "temperature": 0, "max_tokens": NTOK,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    dt = time.time() - t0
    u = r["usage"]; ch = r["choices"][0]["message"]
    return {"text": (ch.get("reasoning") or ch.get("reasoning_content") or "") + "|" + (ch.get("content") or ""),
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "prompt": u["prompt_tokens"],
            "comp": u["completion_tokens"], "sec": round(dt, 2)}


def prompt(tag, n):
    return [{"role": "user", "content": (f"[{tag}] " + "Describe the history of the lighthouse at Eddystone, point {i}. " * 0) +
             " ".join(f"Fact {tag}-{i}: the lighthouse number {i} stood on rock {i * 7 % 13}." for i in range(n))}]


def toks(msgs):
    return post("/tokenize", {"model": M, "messages": msgs, "add_generation_prompt": True,
                              "chat_template_kwargs": {"enable_thinking": False}})["tokens"]


P2, P1 = prompt("B", 90), prompt("A", 90)
ids2, ids1 = toks(P2), toks(P1)
print("prompt tokens P2", len(ids2), "P1", len(ids1), flush=True)

util("reset_prefix_cache")
cold = chat(P2); print("cold      ", {k: v for k, v in cold.items() if k != "text"}, flush=True)
warm = chat(P2); print("natural   ", {k: v for k, v in warm.items() if k != "text"}, flush=True)
lb = util("tetnic_list_blocks", ids2)["result"]
print("list: prefix", lb["cached_prefix_blocks"], "of", lb["full_blocks"], "hybrid", lb.get("hybrid"), flush=True)
t0 = time.time(); ex = util("tetnic_extract_blocks", ids2)
if ex["type"] == "error" or "error" in ex.get("result", {}):
    print("EXTRACT FAILED", ex); sys.exit(1)
ex = ex["result"]
print("extract: num_blocks", ex["num_blocks"], "payload bytes", len(ex["payload"]), "groups", ex["group_kinds"],
      "sig", ex["layers"]["signature"][:12], "took", round(time.time() - t0, 2), flush=True)

# stale-mirror setup: another prompt takes a mirror, then the cache is wiped and P2's pages are inserted
import os
if not os.environ.get("NOOTHER"):
    other = chat(P1); print("other P1  ", {k: v for k, v in other.items() if k != "text"}, flush=True)
print("reset ->", util("reset_prefix_cache").get("result"), "prefix now", util("tetnic_list_blocks", ids2)["result"]["cached_prefix_blocks"], flush=True)
bad = util("tetnic_insert_blocks", ids2, ex["num_blocks"], dict(ex["layers"], signature="0" * 40), ex["payload"])
print("insert with wrong signature ->", bad.get("message") or bad.get("result"), flush=True)
t0 = time.time(); ins = util("tetnic_insert_blocks", ids2, ex["num_blocks"], ex["layers"], ex["payload"])
print("insert:", ins.get("result") or ins, "took", round(time.time() - t0, 2), flush=True)
lb2 = util("tetnic_list_blocks", ids2)["result"]
print("list after insert: prefix", lb2["cached_prefix_blocks"], "state_blocks", lb2.get("state_blocks"), flush=True)
again = util("tetnic_insert_blocks", ids2, ex["num_blocks"], ex["layers"], ex["payload"])
print("insert again (already cached):", again.get("result") or again, flush=True)
hit = chat(P2); print("inserted  ", {k: v for k, v in hit.items() if k != "text"}, flush=True)

ok_warm = cold["text"] == warm["text"]
ok_ins = cold["text"] == hit["text"]
print("RESULT natural==cold:", ok_warm, " inserted==cold:", ok_ins, " cached_tokens inserted:", hit["cached"],
      " expected >=", ex["num_blocks"] * lb["block_size"])
if not ok_ins:
    print("COLD:", cold["text"][:300]); print("INS :", hit["text"][:300])
tps = lambda r: round(r["comp"] / max(r["sec"], 1e-9), 2)
print("end-to-end tok/s (incl. prefill): cold", tps(cold), "natural hit", tps(warm), "inserted hit", tps(hit))

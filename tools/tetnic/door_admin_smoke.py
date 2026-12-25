#!/usr/bin/env python3
"""Smoke test of the IPC door admin API against a LIVE engine (read ops + one reversible live_set).

usage: door_admin_smoke.py [--port 8112] [--key-file ~/.config/tetnic/engine/door-admin.key] [--chat] [--rev]
Changes nothing: live_set and restart_stage are sent with dry_run=True; also a forbidden check (live_set without key).
Success checks assert the documented return fields (DOOR-ADMIN-CONTRACT.md), not only the reply type. --chat sends one short door chat.
"""
import argparse, json, os, sys, time, uuid
import msgspec, zmq
_enc, _dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8112)
ap.add_argument("--key-file", default=os.path.expanduser("~/.config/tetnic/engine/door-admin.key"))
ap.add_argument("--chat", action="store_true")
ap.add_argument("--rev", action="store_true", help="keyed, self-restoring writes: live apply, live_down lower, stage->unstage")
a = ap.parse_args()
s = zmq.Context.instance().socket(zmq.DEALER)
s.setsockopt(zmq.RCVTIMEO, 60000)
s.connect(f"tcp://127.0.0.1:{a.port}")
fails = 0

def call(op, **kw):
    rid = uuid.uuid4().hex[:8]
    s.send(_enc.encode({"op": op, "id": rid, **kw}))
    while True:
        r = _dec.decode(s.recv())
        if r.get("id") == rid and r.get("type") not in ("start", "progress", "delta"):
            return r

def check(label, r, ok):
    global fails
    good = ok(r)
    fails += 0 if good else 1
    print(("PASS " if good else "FAIL ") + label + "  " + json.dumps(r, default=str)[:230])

check("usage list=methods", call("usage", list="methods"), lambda r: r.get("type") == "usage" and bool(r.get("methods") or r.get("index") or r.get("list")))
check("knobs_important", call("knobs_important"), lambda r: r.get("type") == "knobs_important" and isinstance(r.get("knobs"), list) and len(r["knobs"]) > 0)
check("knob_get", call("knob_get", names=["--max-num-seqs", "VLLM_ADAPTIVE_CHUNK_BUSY", "VLLM_KV_ZONES_RECENT"]),
      lambda r: r.get("type") == "knob_get" and all("value" in v and "class" in v for v in (r.get("values") or {}).values()) and len(r.get("values") or {}) == 3)
check("knobs_list live", call("knobs_list", **{"class": "live"}), lambda r: r.get("type") == "knobs_list" and len(r.get("knobs") or []) > 0 and all(k.get("class") == "live" for k in r["knobs"]))
d = call("admin_describe")
check("admin_describe", d, lambda r: r.get("type") == "admin_describe" and r.get("model") and r.get("state") in ("serving", "draining") and "counts" in r and "process" in r)
lg = call("live_get")
check("live_get", lg, lambda r: r.get("type") == "live_get" and isinstance(r.get("values"), dict) and len(r["values"]) > 0 and isinstance(r.get("ceilings"), dict))
pend0 = call("restart_pending")
check("restart_pending", pend0, lambda r: r.get("type") == "restart_pending" and isinstance(r.get("pending"), dict))
check("models_discover", call("models_discover"), lambda r: r.get("type") == "models_discover" and any(m.get("current") for m in (r.get("models") or [])))
check("live_set WITHOUT key -> forbidden", call("live_set", settings={"VLLM_LOGGING_LEVEL": "INFO"}),
      lambda r: r.get("type") == "error" and r.get("code") == "forbidden")
check("usage unknown -> not_found", call("usage", name="NO_SUCH_KNOB_XYZ"),
      lambda r: r.get("type") == "error" and r.get("code") == "not_found")
key = open(a.key_file).read().strip() if os.path.exists(a.key_file) else None
if key:
    check("live_set dry_run (keyed)", call("live_set", settings={"VLLM_LOGGING_LEVEL": "INFO"}, dry_run=True,
          admin_key=key, audit={"caller": "claude", "reason": "door smoke test"}),
          lambda r: r.get("type") == "live_set" and "VLLM_LOGGING_LEVEL" in (r.get("results") or {}) and r["results"]["VLLM_LOGGING_LEVEL"].get("class") == "live")
    check("restart_stage of a LIVE knob (dry_run) -> refused", call("restart_stage", settings={"VLLM_LOGGING_LEVEL": "INFO"}, dry_run=True,
          admin_key=key, audit={"caller": "claude", "reason": "door smoke test"}),
          lambda r: r.get("type") == "error" and r.get("code") == "refused")
    check("restart_pending unchanged after the refused stage", call("restart_pending"),
          lambda r: r.get("type") == "restart_pending" and r.get("pending") == pend0.get("pending"))
else:
    print("SKIP keyed checks: no key file", a.key_file)

def keyed(op, **kw):
    return call(op, admin_key=key, audit={"caller": "claude", "reason": "door smoke --rev"}, **kw)

if a.rev and key:
    # B7.1 real live apply + restore
    old = lg["values"].get("VLLM_LOGGING_LEVEL")
    check("REV live_set VLLM_LOGGING_LEVEL -> WARNING (applied)", keyed("live_set", settings={"VLLM_LOGGING_LEVEL": "WARNING"}),
          lambda r: r.get("type") == "live_set" and r["results"]["VLLM_LOGGING_LEVEL"].get("applied") is True)
    check("REV live_get shows WARNING", call("live_get"), lambda r: r["values"].get("VLLM_LOGGING_LEVEL") == "WARNING")
    keyed("live_set", settings={"VLLM_LOGGING_LEVEL": old})
    check(f"REV restored VLLM_LOGGING_LEVEL={old}", call("live_get"), lambda r: r["values"].get("VLLM_LOGGING_LEVEL") == old)
    # B7.5 live_down lower + restore (idle only)
    ceil = lg["ceilings"].get("--max-num-seqs")
    cur = lg["values"].get("--max-num-seqs", ceil)
    if call("admin_describe").get("in_flight", 1) == 0 and ceil and cur and cur > 1:
        check(f"REV live_down --max-num-seqs {cur} -> {cur-1}", keyed("live_set", settings={"--max-num-seqs": cur - 1}),
              lambda r: r.get("type") == "live_set" and r["results"]["--max-num-seqs"].get("applied") is True)
        check(f"REV raise above ceiling {ceil} -> refused", keyed("live_set", settings={"--max-num-seqs": ceil + 1}),
              lambda r: r.get("type") == "error" and r.get("code") == "refused")
        keyed("live_set", settings={"--max-num-seqs": cur})
        check(f"REV restored --max-num-seqs={cur}", call("live_get"), lambda r: r["values"].get("--max-num-seqs") == cur)
    else:
        print("SKIP REV live_down: engine busy or no ceiling", ceil, cur)
    # B8.1 + B9.1 stage -> unstage of a restart knob at its running value
    kn = "VLLM_KV_ZONES_RECENT"
    kv = call("knob_get", names=[kn])["values"][kn]
    if kv.get("class") == "restart" and not pend0.get("pending"):
        check(f"REV restart_stage {kn}={kv['value']} (running value)", keyed("restart_stage", settings={kn: kv["value"]}),
              lambda r: r.get("type") == "restart_stage" and kn in (r.get("pending") or {}))
        check("REV restart_pending lists it", call("restart_pending"), lambda r: kn in (r.get("pending") or {}))
        check(f"REV restart_unstage {kn}", keyed("restart_unstage", names=[kn]),
              lambda r: r.get("type") == "restart_unstage" and kn in (r.get("removed") or []))
        check("REV restart_pending empty again", call("restart_pending"), lambda r: r.get("pending") == {})
    else:
        print("SKIP REV stage/unstage:", kn, kv.get("class"), "pending already:", pend0.get("pending"))
elif a.rev:
    print("SKIP --rev: no key file", a.key_file)
if a.chat:
    t = time.time()
    r = call("chat", messages=[{"role": "user", "content": "Reply with exactly: door ok"}],
             sampling={"max_tokens": 16, "temperature": 0}, chat_template_kwargs={"enable_thinking": False})
    check(f"chat ({time.time()-t:.1f}s)", r, lambda r: r.get("type") == "done")
print("RESULT", "ALL PASS" if fails == 0 else f"{fails} FAIL")
sys.exit(1 if fails else 0)

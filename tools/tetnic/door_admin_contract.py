#!/usr/bin/env python3
"""Write the IPC door admin contract (Markdown) from a LIVE engine's own USAGE, so the doc cannot drift from code.

usage: door_admin_contract.py [--port 8112] [--out FILE]
Read-only: calls usage / admin_describe / knobs_list only. Needs no admin key. Source of truth stays
vllm/entrypoints/tetnic_admin.py METHODS; regenerate after any change there.
"""
import argparse, json, sys, time, uuid
import msgspec, zmq

_enc, _dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8112)
ap.add_argument("--out", default="-")
a = ap.parse_args()
s = zmq.Context.instance().socket(zmq.DEALER)
s.setsockopt(zmq.RCVTIMEO, 30000)
s.connect(f"tcp://127.0.0.1:{a.port}")


def call(op, **kw):
    rid = uuid.uuid4().hex[:8]
    s.send(_enc.encode({"op": op, "id": rid, **kw}))
    while True:
        r = _dec.decode(s.recv())
        if r.get("id") == rid:
            if r.get("type") == "error":
                raise SystemExit(f"{op}: {r}")
            return r


def j(v):
    return json.dumps(v, default=str, ensure_ascii=False)


desc = call("admin_describe")
methods = call("usage", list="methods")["methods"]
counts = desc.get("counts", {})
L = []
w = L.append
w("# IPC door admin API: contract (generated)\n")
w(f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')} by `tools/tetnic/door_admin_contract.py` from the live engine's own "
  f"`usage` (model `{desc.get('model')}`, aliases {j(desc.get('aliases'))}). Do not edit by hand: change "
  "`vllm/entrypoints/tetnic_admin.py` METHODS and regenerate. Design: vogon-tetnic "
  "`external-interfaces-tetnic-release-1.0.md` §8.7.\n")
w("## Transport and frames\n")
w("- ZMQ **ROUTER** on the engine box, loopback `tcp://127.0.0.1:<VLLM_TETNIC_IPC_PORT>` (8112 on ai-1/ai-3). "
  "Client = **DEALER**, one msgpack map per frame (no envelope frames on the client side).")
w("- Same socket as chat; admin ops are additive under the door `protocol` number (no protocol bump).")
w('- Request: `{"op": <method>, "id": <string chosen by the client>, ...params}`.')
w('- Reply: `{"type": <method>, "id": <same id>, ...result}` or `{"type": "error", "id", "code", "message"}`. '
  "Match replies by `id`; ignore frames for other ids (chat streams share the socket).")
w("- `message` is for logs, not for parsing. Branch on `code` only.")
w("- Keyed methods need `admin_key` = contents of the engine box key file "
  "(`~/.config/tetnic/engine/door-admin.key`, 0600, created on first start; override `VLLM_TETNIC_IPC_ADMIN_KEY_FILE`). "
  "Compared in constant time. Send `audit: {token_id, caller, reason}`; it is logged with the op and params "
  "(the key is never logged).")
w("- **Member rule:** the key never leaves the member. The Java adapter reads the key file and adds `audit` from "
  "the caller's token; towels and portals never see it.\n")
w("## Error codes (admin ops)\n")
w("| code | meaning |\n|---|---|")
for c, m in [("bad_request", "malformed request or a value that does not parse; unknown op"),
             ("forbidden", "keyed method without the right `admin_key`"),
             ("not_found", "unknown knob / method / model path"),
             ("refused", "allowed op, wrong surface: restart-class knob via `live_set`, live_down raised above its "
                         "start value, LIVE knob via `restart_stage`, `admin_stop` without a systemd unit"),
             ("draining", "chats only: the engine is draining for restart/stop (admin ops still answer)"),
             ("engine_gone", "engine dead or shutting down; reconnect later"),
             ("internal", "anything else; the engine logs the traceback")]:
    w(f"| `{c}` | {m} |")
w("")
w("## Knob classes (§8.7.5a)\n")
w(f"- **live** ({counts.get('live', '?')}): `live_set`, takes effect on the next request or scheduler step, lasts "
  "until restart.")
w(f"- **live_down** ({counts.get('live_down', '?')}): `live_set` may only lower it (ceiling = start value, "
  "`live_get.ceilings`); raising = `restart_stage`.")
w(f"- **restart** ({counts.get('restart', '?')}): `restart_stage` -> `restart_pending` -> `admin_restart`.")
w(f"- Total knobs: {counts.get('knobs', '?')}. Help text for the console comes from `usage {{\"name\": X}}` "
  "(KnobUsage `can_be`, `does`). **Do not hard-code a knob table.**\n")
w("## Restart flow (console)\n")
w("1. `restart_stage {settings, dry_run: true}` to validate, then without `dry_run`.\n"
  "2. `restart_pending` to show staged vs running; human confirms.\n"
  "3. `admin_restart {delay_s, after_idle: true, grace_ms}`: replies **before** the restart starts; "
  "the door then goes away for minutes (V100 compile). Poll `admin_describe` until it answers again; "
  "`restart_pending` is empty once applied.\n")
w("## Methods\n")
w("| method | key | summary |\n|---|---|---|")
for m in methods:
    w(f"| `{m['name']}` | {'yes' if m.get('needs_key') else 'no'} | {m.get('summary', '')} |")
w("")
for m in methods:
    u = call("usage", name=m["name"])["usage"]
    acc = u.get("accepts") or {}
    w(f"### `{u['name']}`{'  (keyed, scope `' + str(acc.get('scope')) + '`)' if acc.get('needs_key') else ''}\n")
    w(u.get("summary", "") + "\n")
    ps = acc.get("params") or []
    if ps:
        w("| param | type | req | default | doc |\n|---|---|---|---|---|")
        for p in ps:
            t = p["type"] + (f" {j(p['values'])}" if p.get("values") else "")
            w(f"| `{p['name']}` | {t} | {'yes' if p.get('required') else ''} | "
              f"{'' if p.get('default') is None else '`' + j(p['default']) + '`'} | {p.get('doc') or ''} |")
        w("")
    for k, v in (u.get("changes") or {}).items():
        w(f"- **{k}:** {v}")
    det = u.get("details") or {}
    for k, v in det.items():
        if k == "errors" and isinstance(v, dict):
            w("- **errors:** " + "; ".join(f"`{c}` {t}" for c, t in v.items()))
        else:
            w(f"- **{k}:** {v}")
    if u.get("example"):
        w(f"- **example:** `{u['example']}`")
    w("")
txt = "\n".join(L) + "\n"
(sys.stdout.write(txt) if a.out == "-" else open(a.out, "w").write(txt))

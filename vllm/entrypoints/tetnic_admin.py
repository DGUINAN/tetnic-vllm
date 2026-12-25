# SPDX-License-Identifier: Apache-2.0
"""IPC door admin API (tetnic): the METHOD table, USAGE, and the handlers behind them.

Design: vogon-tetnic ``external-interfaces-tetnic-release-1.0.md`` §8.7; knobs: ``tetnic_knobs.py``.

Every method is one door op, ``{"op": <name>, "id", ...params}`` -> ``{"type": <name>, "id", ...result}`` or the
door's usual error frame. Methods that change anything need ``"admin_key"`` (the contents of the door admin key
file, created 0600 on first start) and should carry ``"audit": {token_id, caller, reason}``, which is logged with
the op. ``usage`` describes every knob and every method; it needs no key.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import secrets
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from vllm.entrypoints import tetnic_knobs as K
from vllm.logger import init_logger

logger = init_logger(__name__)

KEY_FILE = Path(os.environ.get("VLLM_TETNIC_IPC_ADMIN_KEY_FILE", str(K.STATE_DIR / "door-admin.key")))


def load_admin_key() -> str:
    """The door admin key: read KEY_FILE, creating it (0600, random) if it does not exist."""
    try:
        return KEY_FILE.read_text().strip()
    except FileNotFoundError:
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_hex(32)
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(key + "\n")
        logger.info("tetnic admin: created door admin key %s (0600)", KEY_FILE)
        return key


@dataclass
class MethodSpec:
    name: str
    handler: Callable[[Any, dict], Awaitable[dict]]
    needs_key: bool
    summary: str
    accepts: list[dict] = field(default_factory=list)   # [{name, type, required, default, values, doc}]
    changes: dict = field(default_factory=dict)          # {state, persistence, side_effects, reversible_by}
    details: dict = field(default_factory=dict)          # {returns, errors, timing, notes}
    scope: str = "admin:model"
    example: str = ""

    def as_usage(self) -> dict:
        """MethodUsage (Daniel 2026-11-15): what the call accepts, what it changes, details."""
        return {"name": self.name, "kind": "method", "summary": self.summary,
                "accepts": {"params": self.accepts, "needs_key": self.needs_key,
                            "scope": self.scope if self.needs_key else "read"},
                "changes": self.changes, "details": self.details, "example": self.example}


METHODS: dict[str, MethodSpec] = {}


def method(name: str, needs_key: bool, summary: str, accepts=(), changes=None, details=None, example="",
           scope="admin:model"):
    def deco(fn):
        METHODS[name] = MethodSpec(name, fn, needs_key, summary, list(accepts), changes or {}, details or {}, scope,
                                   example)
        return fn
    return deco


def P(name, type_, required=False, default=None, values=None, doc=""):
    return {"name": name, "type": type_, "required": required, "default": default, "values": values, "doc": doc}


class AdminError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


async def dispatch(server, op: str, req: dict) -> dict:
    spec = METHODS[op]
    if spec.needs_key:
        given = str(req.get("admin_key") or "")
        if not given or not hmac.compare_digest(given, server.admin_key):
            raise AdminError("forbidden", f"{op} needs the door admin key ({KEY_FILE})")
        logger.info("tetnic admin: %s audit=%s params=%s", op, json.dumps(req.get("audit")),
                    json.dumps({k: v for k, v in req.items() if k not in ("op", "id", "admin_key", "audit")},
                               default=str)[:2000])
    return await spec.handler(server, req)


# --------------------------------------------------------------------------------------------- helpers
def _reg(server) -> K.Registry:
    if server.registry is None:
        server.registry = K.Registry(server.args)
    return server.registry


def _settings(req: dict) -> dict:
    s = req.get("settings")
    if not isinstance(s, dict) or not s:
        raise AdminError("bad_request", 'need "settings": {name: value, ...}')
    return s


async def _core(server, util: str, *args):
    return await server.engine.engine_core.call_utility_async(util, *args)


async def _live_values(server, reg: K.Registry) -> dict:
    """Current values of every LIVE / LIVE_DOWN knob, read from the process that owns it."""
    out = {}
    core = sched = None
    try:
        core = await _core(server, "tetnic_live_get")
    except Exception as e:  # noqa: BLE001
        logger.warning("tetnic admin: tetnic_live_get unavailable: %r", e)
    try:
        sched = (await _core(server, "tetnic_scheduler")).get("settings")
    except Exception as e:  # noqa: BLE001
        logger.warning("tetnic admin: tetnic_scheduler unavailable: %r", e)
    for name, route in reg.apply_route.items():
        where, key = route.split(":", 1)
        if where == "door":
            out[name] = server.cfg.get(key)
        elif where == "core" and core:
            out[name] = (core.get(key) or {}).get("value")
        elif where == "sched" and sched:
            out[name] = sched.get(key)
        else:
            out[name] = reg.current(name)
    return out


def _restart_via_systemd(action: str) -> str | None:
    unit = K.systemd_unit()
    if not unit or not shutil.which("systemctl"):
        return None
    user = "/user.slice/" in Path("/proc/self/cgroup").read_text()
    cmd = ["systemctl"] + (["--user"] if user else []) + ["--no-block", action, unit]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)

    def _watch() -> None:
        # systemctl validates the operation (polkit!) before queueing it; the denial arrives within milliseconds.
        # Swallowing it made a refused restart report success (measured 11-23: "Access denied ... interactive
        # authentication" went to DEVNULL while the API said "scheduled"). Surface it instead.
        try:
            _, err = proc.communicate(timeout=15)
        except Exception:
            return
        if proc.returncode == -15:
            # SIGTERM to the systemctl client means systemd stopped our whole cgroup — the restart is happening.
            logger.info("tetnic admin: %s issued (systemctl client killed with the unit as expected)", action)
        elif proc.returncode != 0:
            logger.error("tetnic admin: %s FAILED: %s (rc=%s) — engine NOT restarting; grant the unit to this "
                         "user via polkit or run the restart as root", action, (err or "").strip()[:200],
                         proc.returncode)

    threading.Thread(target=_watch, daemon=True).start()
    return " ".join(cmd)


async def _drain(server, grace_ms: int) -> dict:
    server.draining = True
    t0 = time.monotonic()
    while server.running and (time.monotonic() - t0) * 1000 < grace_ms:
        await asyncio.sleep(0.25)
    return {"drained": not server.running, "in_flight_at_end": len(server.running),
            "waited_ms": int((time.monotonic() - t0) * 1000)}


# --------------------------------------------------------------------------------------------- USAGE
@method("usage", False, "Look up USAGE for a knob or a method, search both, or list them.",
        accepts=[P("name", "string", doc="a knob (env name, engine flag, or VLLM_ARG_ alias) or a method name"),
                 P("search", "string", doc="substring over names and summaries (knobs and methods)"),
                 P("list", "enum", values=["knobs", "methods", "live", "live_down", "restart", "important"],
                   doc="an index")],
        changes={"state": "nothing (read)"},
        details={"returns": "name -> KnobUsage {can_be, does} or MethodUsage {accepts, changes, details}; search -> "
                            "matches; list -> index", "errors": {"not_found": "no knob or method by that name"},
                 "notes": "One of name / search / list. Secret-typed knob values are redacted."},
        example='usage {"name": "VLLM_ADAPTIVE_CHUNK_BUSY"}')
async def _usage(server, req):
    reg = _reg(server)
    if req.get("name"):
        n = str(req["name"])
        if n in METHODS:
            return {"usage": METHODS[n].as_usage()}
        pend = K.load_pending().get("settings", {})
        u = reg.usage(n, pending=pend)
        if u is None:
            raise AdminError("not_found", f"no knob or method named {n!r}")
        r = reg.resolve(n)
        if r in reg.apply_route:
            u["can_be"]["current"] = (await _live_values(server, reg)).get(r, u["can_be"]["current"])
        return {"usage": u}
    if req.get("search"):
        t = str(req["search"]).lower()
        meth = [{"name": m.name, "kind": "method", "summary": m.summary} for m in METHODS.values()
                if t in m.name.lower() or t in m.summary.lower()]
        return {"matches": meth + reg.search(t)}
    what = req.get("list") or "methods"
    if what == "methods":
        return {"methods": [{"name": m.name, "summary": m.summary, "needs_key": m.needs_key} for m in METHODS.values()]}
    if what == "important":
        return {"knobs": reg.important()}
    if what == "knobs":
        return {"knobs": reg.listing()}
    if what in K.CLASSES:
        return {"knobs": reg.listing(klass=what)}
    raise AdminError("bad_request", f"list must be one of knobs, methods, live, live_down, restart, important")


@method("knobs_important", False, "The most important knobs, most important first (an array of names).",
        accepts=[P("detail", "bool", default=False, doc="also return class, current value and summary for each")],
        changes={"state": "nothing (read)"},
        details={"returns": "knobs: [name, ...] sorted most -> least important; with detail: [{name, class, current, "
                            "summary}]", "notes": "Curated ranking in tetnic_knobs.IMPORTANT."},
        example='knobs_important {"detail": true}')
async def _important(server, req):
    reg = _reg(server)
    names = reg.important()
    if not req.get("detail"):
        return {"knobs": names}
    live = await _live_values(server, reg)
    return {"knobs": [{"name": n, "class": reg.knobs[n].klass, "current": live.get(n, reg.current(n)),
                       "summary": reg.knobs[n].summary} for n in names]}


@method("knob_get", False, "Current values of the named knobs (live values read from their owner process).",
        accepts=[P("names", "list", required=True, doc="knob names (env, engine flag, or VLLM_ARG_ alias)")],
        changes={"state": "nothing (read)"},
        details={"returns": "values: {name: {value, class, pending?}}", "errors": {"not_found": "unknown name"}},
        example='knob_get {"names": ["--max-num-seqs", "VLLM_ADAPTIVE_CHUNK_BUSY"]}')
async def _knob_get(server, req):
    reg = _reg(server)
    names = req.get("names")
    if not isinstance(names, list) or not names:
        raise AdminError("bad_request", 'need "names": [..]')
    pend = K.load_pending().get("settings", {})
    live = await _live_values(server, reg)
    out = {}
    for n in names:
        r = reg.resolve(str(n))
        if r is None:
            raise AdminError("not_found", f"no knob named {n!r}")
        s = reg.knobs[r]
        v = live.get(r, reg.current(r))
        out[r] = {"value": "<redacted>" if s.secret and v else v, "class": s.klass}
        if r in pend:
            out[r]["pending"] = "<redacted>" if s.secret else pend[r]
    return {"values": out}


@method("knobs_list", False, "List knobs, optionally filtered by class, kind or a search string.",
        accepts=[P("class", "enum", values=list(K.CLASSES)), P("kind", "enum", values=["engine_arg", "env", "door"]),
                 P("search", "string")],
        changes={"state": "nothing (read)"},
        details={"returns": "knobs: [{name, class, kind, type, summary, rank}] (important first, then by name)"},
        example='knobs_list {"class": "live"}')
async def _knobs_list(server, req):
    reg = _reg(server)
    if req.get("search"):
        return {"knobs": reg.search(str(req["search"]), limit=500)}
    return {"knobs": reg.listing(klass=req.get("class"), kind=req.get("kind"))}


def loaded_facts(server) -> dict:
    """Model facts of what this engine has loaded, for the knob applicability filter (tetnic_knobs.APPLIES)."""
    facts: dict = {}
    try:
        mc = server.engine.model_config
        model = str(getattr(mc, "model", "") or "")
        facts["format"] = "gguf" if model.endswith(".gguf") or "gguf" in str(getattr(mc, "quantization", "")).lower() \
            else "safetensors"
        hf = getattr(mc, "hf_config", None)
        text = getattr(hf, "text_config", None) or hf
        experts = getattr(text, "num_experts", None) or getattr(text, "num_local_experts", None) \
            or getattr(text, "n_routed_experts", None)
        facts["moe"] = bool(experts and int(experts) > 1)
        layer_types = [str(t) for t in (getattr(text, "layer_types", None) or [])]
        facts["hybrid"] = any("linear" in t or "mamba" in t for t in layer_types) or bool(getattr(mc, "is_hybrid", False))
        facts["mm"] = bool(getattr(mc, "is_multimodal_model", False))
        facts["spec"] = bool(getattr(server.args, "speculative_config", None))
        facts["tp"] = int(getattr(server.args, "tensor_parallel_size", 1) or 1)
        facts["pp"] = int(getattr(server.args, "pipeline_parallel_size", 1) or 1)
        facts["architecture"] = (getattr(hf, "architectures", None) or [None])[0]
    except Exception:  # noqa: BLE001 - facts are a filter hint; a missing one must never fail the call
        logger.debug("tetnic knobs: loaded facts incomplete", exc_info=True)
    try:
        from vllm.platforms import current_platform  # noqa: PLC0415
        facts["platform"] = "cuda" if current_platform.is_cuda() else "rocm" if current_platform.is_rocm() \
            else "cpu" if current_platform.is_cpu() else str(getattr(current_platform, "device_type", "") or "")
        if facts["platform"] == "cuda":
            cap = current_platform.get_device_capability()
            facts["gpu"] = f"sm{cap.major}{cap.minor}" if cap else None
    except Exception:  # noqa: BLE001
        pass
    return facts


@method("knob_catalogue", False, "Knobs with descriptions, type, range, live/restart, origin (tetnic|vllm), most "
        "important first, filtered to the knobs that apply to a model.",
        accepts=[P("facts", "json", doc="model facts {format, moe, hybrid, mm, spec, platform, gpu, tp}; merged over "
                                        "the loaded model's (request wins)"),
                 P("applicable_only", "bool", default=True, doc="false: also return knobs that do not apply, "
                                                               "marked applicable=false"),
                 P("search", "string", doc="substring of name, summary or effect"),
                 P("origin", "enum", values=["tetnic", "vllm"]), P("class", "enum", values=list(K.CLASSES)),
                 P("limit", "int", default=400)],
        changes={"state": "nothing (read)"},
        details={"returns": "knobs: [{name, kind, class, origin, rank, type, default, values, units, range {min, max?, "
                            "step}, summary, effect, trade_off, related, applies, applicable, secret, env_alias}], "
                            "total, hidden_not_applicable, facts, upstream_ref, counts {tetnic, vllm}",
                 "notes": "origin comes from tetnic_knobs_upstream.json (tools/tetnic/knob_origins.py); applicability "
                          "from tetnic_knobs.APPLIES. Unknown facts never hide a knob."},
        example='knob_catalogue {"facts": {"format": "gguf", "hybrid": true, "spec": true, "gpu": "sm70"}}')
async def _knob_catalogue(server, req):
    reg = _reg(server)
    facts = req.get("facts")
    if facts is not None and not isinstance(facts, dict):
        raise AdminError("bad_request", '"facts" must be an object')
    # the request describes the model (format, hybrid, draft...); the running engine knows the box (platform, GPU),
    # so the loaded facts are the base and the request overrides them
    facts = {**loaded_facts(server), **(facts or {})}
    out = reg.catalogue(facts=facts, search=req.get("search"), origin=req.get("origin"), klass=req.get("class"),
                        applicable_only=req.get("applicable_only", True) is not False,
                        limit=int(req.get("limit") or 400))
    out["facts_source"] = "request" if req.get("facts") is not None else "loaded model"
    return out


@method("admin_describe", False, "What this engine is running: model, process, state, important knobs, pending.",
        changes={"state": "nothing (read)"},
        details={"returns": "model, aliases, max_model_len, process {pid, unit, instance, started_at}, state "
                            "(serving|draining), in_flight, important [{name, class, current, pending?}], pending, "
                            "reload_pending, counts {knobs, live, live_down, restart}"},
        example="admin_describe {}")
async def _describe(server, req):
    reg = _reg(server)
    mc = server.engine.model_config
    pend = K.load_pending().get("settings", {})
    live = await _live_values(server, reg)
    imp = []
    for n in reg.important():
        row = {"name": n, "class": reg.knobs[n].klass, "current": live.get(n, reg.current(n))}
        if n in pend:
            row["pending"] = pend[n]
        imp.append(row)
    names = mc.served_model_name if isinstance(mc.served_model_name, list) else [mc.served_model_name]
    return {"model": names[0] if names else None, "aliases": list(getattr(server.args, "served_model_name", []) or []),
            "max_model_len": mc.max_model_len,
            "process": {"pid": os.getpid(), "unit": K.systemd_unit(), "instance": K.instance_name(),
                        "started_at": server.started_at},
            "state": "draining" if server.draining else "serving", "in_flight": len(server.running),
            "important": imp, "pending": pend, "reload_pending": bool(pend),
            "counts": {"knobs": len(reg.knobs), **{c: sum(s.klass == c for s in reg.knobs.values())
                                                   for c in K.CLASSES}}}


# --------------------------------------------------------------------------------------------- LIVE surface
@method("live_get", False, "Current values of every LIVE and LIVE_DOWN knob, from their owner processes.",
        changes={"state": "nothing (read)"},
        details={"returns": "values: {name: value}, ceilings: {name: start value} for live_down knobs"},
        example="live_get {}")
async def _live_get(server, req):
    reg = _reg(server)
    return {"values": await _live_values(server, reg), "ceilings": reg.start_values}


@method("live_set", True, "Change LIVE knobs on the running engine now (all-or-nothing).",
        accepts=[P("settings", "json", required=True, doc="{knob name: new value}"),
                 P("dry_run", "bool", default=False, doc="validate and classify only"),
                 P("audit", "json", doc="{token_id, caller, reason}, logged with the change")],
        changes={"state": "each knob in the process that owns it (door, EngineCore); seen from the next request "
                          "or scheduler step",
                 "persistence": "until the engine restarts (then the unit's value applies again)",
                 "side_effects": "logged; live_down knobs may only be lowered",
                 "reversible_by": "live_set with the old value (returned as 'old')"},
        details={"returns": "results: {name: {class, applied, old, new}}",
                 "errors": {"forbidden": "missing/wrong admin key", "not_found": "unknown knob",
                            "refused": "a restart-class knob (use restart_stage), or a live_down knob raised above "
                                       "its start value", "bad_request": "a value that does not parse"},
                 "notes": "Validates every key before applying any. Order: EngineCore, scheduler, door."},
        example='live_set {"settings": {"VLLM_ADAPTIVE_CHUNK_BUSY": 1024}, "admin_key": "...", '
                '"audit": {"caller": "garkbit", "reason": "smoother decode"}}')
async def _live_set(server, req):
    reg = _reg(server)
    settings = _settings(req)
    plan, results = [], {}
    for name, value in settings.items():
        r = reg.resolve(str(name))
        if r is None:
            raise AdminError("not_found", f"no knob named {name!r}")
        s = reg.knobs[r]
        if s.klass == K.RESTART or r not in reg.apply_route:
            raise AdminError("refused", f"{r} is a restart knob; use restart_stage")
        try:
            v = reg.coerce(r, value)
        except (ValueError, TypeError) as e:
            raise AdminError("bad_request", f"{r}: {e}") from None
        if s.klass == K.LIVE_DOWN:
            ceil = reg.start_values.get(r)
            try:
                if ceil is not None and v > int(ceil):
                    raise AdminError("refused", f"{r}: {v} exceeds the start value {ceil}; raising needs "
                                                f"restart_stage + admin_restart")
            except (TypeError, ValueError):
                pass
        plan.append((r, v))
    old = await _live_values(server, reg)
    if req.get("dry_run"):
        return {"results": {r: {"class": reg.knobs[r].klass, "applied": False, "old": old.get(r), "new": v}
                            for r, v in plan}, "dry_run": True}
    core, sched, door = {}, {}, {}
    for r, v in plan:
        where, key = reg.apply_route[r].split(":", 1)
        {"core": core, "sched": sched, "door": door}[where][key] = v
    if core:
        try:
            await _core(server, "tetnic_live_set", core)
        except Exception as e:  # noqa: BLE001  EngineCore validates all-or-nothing itself
            raise AdminError("refused", f"EngineCore refused: {e}") from None
    if sched:
        await _core(server, "tetnic_scheduler", sched)
    for key, v in door.items():
        server.set_cfg(key, v)
    for r, v in plan:
        reg.live_overrides[r] = v
        results[r] = {"class": reg.knobs[r].klass, "applied": True, "old": old.get(r), "new": v}
    return {"results": results}


# --------------------------------------------------------------------------------------------- RESTART surface
@method("restart_stage", True, "Stage settings for the next engine start (restart-class knobs, or raising a "
                               "live_down knob).",
        accepts=[P("settings", "json", required=True, doc="{knob name: value}; null removes the knob at next start"),
                 P("dry_run", "bool", default=False), P("audit", "json")],
        changes={"state": f"the pending file ({K.STATE_DIR}/<instance>.pending.json)",
                 "persistence": "until the next start applies it (then moved to <instance>.applied.json)",
                 "side_effects": "none on the running engine", "reversible_by": "restart_unstage"},
        details={"returns": "staged: {name: value}, pending: the whole pending set",
                 "errors": {"refused": "a LIVE knob (use live_set)", "not_found": "unknown knob",
                            "bad_request": "a value that does not parse"},
                 "notes": "Engine flags go onto the command line at the next start; env knobs into the environment."},
        example='restart_stage {"settings": {"--max-num-seqs": 2, "VLLM_KV_ZONES_SEATS": 2}, "admin_key": "..."}')
async def _restart_stage(server, req):
    reg = _reg(server)
    settings = _settings(req)
    staged = {}
    for name, value in settings.items():
        r = reg.resolve(str(name))
        if r is None:
            raise AdminError("not_found", f"no knob named {name!r}")
        if reg.knobs[r].klass == K.LIVE:
            raise AdminError("refused", f"{r} is a LIVE knob; use live_set")
        try:
            staged[r] = None if value is None else reg.coerce(r, value)
        except (ValueError, TypeError) as e:
            raise AdminError("bad_request", f"{r}: {e}") from None
    pend = K.load_pending()
    if req.get("dry_run"):
        return {"staged": staged, "dry_run": True, "pending": {**pend.get("settings", {}), **staged}}
    pend.setdefault("settings", {}).update(staged)
    pend["audit"] = req.get("audit")
    pend["staged_at"] = time.time()
    K.save_pending(pend)
    return {"staged": staged, "pending": pend["settings"]}


@method("restart_unstage", True, "Drop staged settings.",
        accepts=[P("names", "list", required=True, doc="knob names; ['*'] drops all")],
        changes={"state": "the pending file", "persistence": "permanent", "reversible_by": "restart_stage"},
        details={"returns": "removed: [names], pending: the remaining set"},
        example='restart_unstage {"names": ["--max-num-seqs"], "admin_key": "..."}')
async def _restart_unstage(server, req):
    reg = _reg(server)
    names = req.get("names")
    if not isinstance(names, list) or not names:
        raise AdminError("bad_request", 'need "names": [..]')
    pend = K.load_pending()
    cur = pend.setdefault("settings", {})
    if names == ["*"]:
        removed = sorted(cur)
        cur.clear()
    else:
        removed = []
        for n in names:
            r = reg.resolve(str(n)) or str(n)
            if r in cur:
                del cur[r]
                removed.append(r)
    if not cur:  # nothing staged any more: no stage time or audit to report
        pend.pop("staged_at", None)
        pend.pop("audit", None)
    K.save_pending(pend)
    return {"removed": removed, "pending": cur}


@method("restart_pending", False, "The staged settings beside their running values.",
        changes={"state": "nothing (read)"},
        details={"returns": "pending: {name: {staged, running}}, staged_at, audit"},
        example="restart_pending {}")
async def _restart_pending(server, req):
    reg = _reg(server)
    pend = K.load_pending()

    def running(n):  # typed like `staged` (env knobs read back as strings)
        if n not in reg.knobs:
            return None
        v = reg.current(n)
        try:
            return None if v is None else reg.coerce(n, v)
        except (ValueError, TypeError):
            return v
    return {"pending": {n: {"staged": v, "running": running(n)}
                        for n, v in (pend.get("settings") or {}).items()},
            "staged_at": pend.get("staged_at"), "audit": pend.get("audit")}


# --------------------------------------------------------------------------------------------- lifecycle
@method("admin_drain", True, "Stop accepting new door chats and wait for running ones to finish.",
        accepts=[P("grace_ms", "int", default=120000, doc="give up waiting after this long (nothing is aborted)")],
        changes={"state": "door refuses new chats with error 'draining'", "persistence": "until admin_undrain or "
                          "restart", "side_effects": "HTTP (OpenAI) requests are NOT drained",
                 "reversible_by": "admin_undrain"},
        details={"returns": "drained, in_flight_at_end, waited_ms", "timing": "blocks up to grace_ms"},
        example='admin_drain {"grace_ms": 60000, "admin_key": "..."}')
async def _drain_op(server, req):
    return await _drain(server, int(req.get("grace_ms", 120000)))


@method("admin_undrain", True, "Accept new door chats again.",
        changes={"state": "door accepts chats", "reversible_by": "admin_drain"},
        details={"returns": "state"}, example='admin_undrain {"admin_key": "..."}')
async def _undrain(server, req):
    server.draining = False
    return {"state": "serving"}


async def _lifecycle(server, req, action: str) -> dict:
    after_idle = bool(req.get("after_idle", True))
    grace_ms = int(req.get("grace_ms", 120000))
    delay_s = float(req.get("delay_s", 0))
    unit = K.systemd_unit()
    if action == "stop" and not unit:
        raise AdminError("refused", "stop needs a systemd unit (this engine was not started by one)")

    async def go():
        await asyncio.sleep(delay_s)
        if after_idle:
            await _drain(server, grace_ms)
        cmd = _restart_via_systemd(action)
        if cmd:
            logger.warning("tetnic admin: %s requested: %s", action, cmd)
        else:
            logger.warning("tetnic admin: restart requested, no systemd unit: SIGTERM to self (Restart=always "
                           "or a supervisor must bring the engine back)")
            os.kill(os.getpid(), signal.SIGTERM)

    server.lifecycle_task = asyncio.create_task(go())
    return {"scheduled_in_s": delay_s, "after_idle": after_idle, "grace_ms": grace_ms, "unit": unit,
            "via": "systemctl --no-block" if unit else "SIGTERM", "will_apply": K.load_pending().get("settings", {})}


_LIFE_PARAMS = [P("delay_s", "float", default=0, doc="wait this long first (an agent can finish its turn)"),
                P("after_idle", "bool", default=True, doc="drain first: wait for running door chats"),
                P("grace_ms", "int", default=120000, doc="drain ceiling; nothing is aborted before it"),
                P("audit", "json")]


@method("admin_restart", True, "Restart this engine (vLLM): drain, then restart its unit; staged settings apply.",
        accepts=_LIFE_PARAMS,
        changes={"state": "the engine process is replaced; pending settings become the running ones",
                 "persistence": "the new process", "side_effects": "every model client of this engine is "
                 "interrupted for the restart time (minutes on V100); the member's own mind if it is served here",
                 "reversible_by": "none (restage the old values and restart again)"},
        details={"returns": "scheduled_in_s, after_idle, grace_ms, unit, via, will_apply",
                 "timing": "replies BEFORE the restart starts", "notes": "Refusing to restart the caller's own "
                 "model is the member's decision (it knows which agent is served here)."},
        example='admin_restart {"delay_s": 90, "after_idle": true, "admin_key": "..."}')
async def _restart(server, req):
    return await _lifecycle(server, req, "restart")


@method("admin_stop", True, "Unload: drain, then stop this engine's unit (the model stops being served).",
        accepts=_LIFE_PARAMS,
        changes={"state": "engine stopped; the door goes away with it", "persistence": "until the unit is started",
                 "side_effects": "nothing answers on this model until started again",
                 "reversible_by": "systemctl start <unit> (member / supervisor; not reachable through this door)"},
        details={"returns": "as admin_restart", "errors": {"refused": "not running under a systemd unit"}},
        example='admin_stop {"after_idle": true, "admin_key": "..."}')
async def _stop(server, req):
    return await _lifecycle(server, req, "stop")


# --------------------------------------------------------------------------------------------- models
MODEL_DIR = Path(os.environ.get("VLLM_TETNIC_MODEL_DIR", str(Path.home() / "models")))


@method("models_discover", False, "List model files and directories this engine could load.",
        accepts=[P("dir", "path", default=str(MODEL_DIR), doc="root to scan (VLLM_TETNIC_MODEL_DIR)"),
                 P("max_depth", "int", default=3)],
        changes={"state": "nothing (read)"},
        details={"returns": "models: [{path, format: gguf|hf, size_gib, current}]"},
        example="models_discover {}")
async def _discover(server, req):
    root = Path(str(req.get("dir") or MODEL_DIR)).expanduser()
    depth = int(req.get("max_depth", 3))
    cur = str(getattr(server.args, "model", "") or "")
    out = []
    if root.is_dir():
        for p in root.rglob("*"):
            if len(p.relative_to(root).parts) > depth:
                continue
            if p.is_file() and p.suffix == ".gguf" and "mmproj" not in p.name:
                out.append({"path": str(p), "format": "gguf", "size_gib": round(p.stat().st_size / 2**30, 2),
                            "current": str(p) == cur})
            elif p.is_dir() and (p / "config.json").exists() and any(p.glob("*.safetensors")):
                size = sum(f.stat().st_size for f in p.glob("*.safetensors"))
                out.append({"path": str(p), "format": "hf", "size_gib": round(size / 2**30, 2),
                            "current": str(p) == cur})
    out.sort(key=lambda m: m["path"])
    return {"dir": str(root), "models": out}


_MODEL_PARAMS = [P("model", "path", required=True, doc="weights: a .gguf file or an HF model directory"),
                 P("served_model_name", "list", doc="ids clients use; first is reported"),
                 P("tokenizer", "path", doc="tokenizer path (GGUF models usually need one)"),
                 P("settings", "json", doc="other restart knobs to stage with it, e.g. {\"--max-model-len\": 65536}"),
                 P("audit", "json")]


async def _stage_model(server, req) -> dict:
    model = req.get("model")
    if not model:
        raise AdminError("bad_request", 'need "model"')
    if not Path(str(model)).expanduser().exists():
        raise AdminError("not_found", f"model path {model!r} does not exist on this box")
    settings = dict(req.get("settings") or {})
    settings["--model"] = str(model)
    if req.get("served_model_name"):
        smn = req["served_model_name"]
        settings["--served-model-name"] = " ".join(smn) if isinstance(smn, list) else str(smn)
    if req.get("tokenizer"):
        settings["--tokenizer"] = str(req["tokenizer"])
    return await _restart_stage(server, {**req, "settings": settings})


@method("model_set_default", True, "Change the model this engine serves at its next start (stage only).",
        accepts=_MODEL_PARAMS,
        changes={"state": "pending file: --model (+ --served-model-name, --tokenizer, extra settings)",
                 "persistence": "until the next start", "side_effects": "none until admin_restart",
                 "reversible_by": "restart_unstage"},
        details={"returns": "staged, pending", "errors": {"not_found": "model path missing"},
                 "notes": "One V100 per box: this engine serves one model; switching = stage + admin_restart."},
        example='model_set_default {"model": "/opt/models/X.gguf", "served_model_name": ["marvin"], '
                '"admin_key": "..."}')
async def _set_default(server, req):
    return await _stage_model(server, req)


@method("model_load", True, "Load a model: stage it as this engine's model, then restart (drain first).",
        accepts=_MODEL_PARAMS + _LIFE_PARAMS[:3],
        changes={"state": "pending model settings, then the engine restarts on them",
                 "side_effects": "as admin_restart", "reversible_by": "model_load with the previous model"},
        details={"returns": "staged, pending, restart: {...admin_restart reply}"},
        example='model_load {"model": "/opt/models/X.gguf", "delay_s": 60, "admin_key": "..."}')
async def _model_load(server, req):
    staged = await _stage_model(server, req)
    return {**staged, "restart": await _lifecycle(server, req, "restart")}

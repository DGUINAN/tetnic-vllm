# SPDX-License-Identifier: Apache-2.0
"""IPC door admin API: knob table, USAGE, LIVE and RESTART surfaces, drain, lifecycle, models.

Real ZMQ sockets and the real door; a stub engine whose utilities record what reached "EngineCore".
Design: vogon-tetnic external-interfaces-tetnic-release-1.0.md §8.7; code: tetnic_knobs.py, tetnic_admin.py.
"""
import asyncio
import json
import os
import socket
import sys
from types import SimpleNamespace

import msgspec
import pytest
import zmq
import zmq.asyncio


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_TETNIC_INSTANCE", "testengine")
    from vllm.entrypoints import tetnic_admin, tetnic_knobs
    monkeypatch.setattr(tetnic_knobs, "STATE_DIR", tmp_path)
    monkeypatch.setattr(tetnic_admin, "KEY_FILE", tmp_path / "door-admin.key")
    yield tmp_path


class _Tok:
    unk_token_id = None
    eos_token_id = 0

    def __init__(self):
        self.kwargs = []

    def convert_tokens_to_ids(self, s):
        return {"<think>": 1, "</think>": 2}.get(s, 3)

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kw):
        self.kwargs.append(kw)
        return [5, 6, 7]


class _Engine:
    def __init__(self):
        self.model_config = SimpleNamespace(max_model_len=1000, served_model_name="stub")
        self.calls = []
        self.core = {"admission_headroom_steps": 256, "max_num_active_seqs": 4, "max_num_scheduled_tokens": 4096,
                     "long_prefill_token_threshold": 4096}
        self.sched = {"enabled": True, "alone": 0, "busy": 1648, "busy_min": 1, "stall_s": 0.0}
        self.engine_core = SimpleNamespace(call_utility_async=self._util)
        self.tok = _Tok()

    def get_tokenizer(self):
        return self.tok

    async def _util(self, name, *args):
        self.calls.append((name, args))
        if name == "tetnic_live_get":
            out = {k: {"value": v, "ceiling": None} for k, v in self.core.items()}
            out["max_num_active_seqs"]["ceiling"] = 4
            return out
        if name == "tetnic_live_set":
            upd = args[0]
            if "max_num_active_seqs" in upd and upd["max_num_active_seqs"] > 4:
                raise ValueError("exceeds the start value 4")
            res = {k: {"old": self.core.get(k), "new": v} for k, v in upd.items()}
            self.core.update(upd)
            return res
        if name == "tetnic_scheduler":
            if args and args[0]:
                self.sched.update(args[0])
            return {"settings": dict(self.sched), "stats": {}}
        raise AssertionError(name)


def _door(eng=None, args=None):
    from vllm.entrypoints import tetnic_ipc
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    args = args or SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4096, model="/m/a.gguf",
                                   served_model_name=["stub"], default_chat_template_kwargs=None)
    return tetnic_ipc.TetnicIpcServer(eng or _Engine(), "127.0.0.1", port, args), port


async def _call(door, port, msgs, wait_s=15.0):
    """Send messages through a real DEALER and collect one reply per message."""
    task = asyncio.create_task(door.serve())
    ctx = zmq.asyncio.Context.instance()
    d = ctx.socket(zmq.DEALER)
    d.connect(f"tcp://127.0.0.1:{port}")
    enc, dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
    out = []
    try:
        for m in msgs:
            await d.send(enc.encode(m))
            out.append(dec.decode(await asyncio.wait_for(d.recv(), wait_s)))
    finally:
        d.close(0)
        task.cancel()
        door.sock.close(0)
    return out


def _key(door):
    return door.admin_key


# ------------------------------------------------------------------------------------------ knob table + USAGE
def test_registry_covers_engine_args_envs_and_inventory():
    from vllm.entrypoints import tetnic_knobs as K
    r = K.Registry()
    kinds = {s.kind for s in r.knobs.values()}
    assert {"engine_arg", "env", "door"} <= kinds
    assert sum(s.kind == "engine_arg" for s in r.knobs.values()) > 200
    assert sum(s.kind == "env" for s in r.knobs.values()) > 300
    assert set(K.IMPORTANT) <= set(r.knobs), "every important knob must resolve"
    assert r.resolve("VLLM_ARG_MAX_NUM_SEQS") == "--max-num-seqs"
    assert r.knobs["--max-num-seqs"].klass == K.LIVE_DOWN
    assert r.knobs["--kv-cache-dtype"].klass == K.RESTART
    assert r.knobs["VLLM_ADAPTIVE_CHUNK_BUSY"].klass == K.LIVE


def test_usage_shapes_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("VLLM_API_KEY", "sekrit")
    door, port = _door()
    replies = asyncio.run(_call(door, port, [
        {"op": "usage", "id": "1", "name": "VLLM_ADAPTIVE_CHUNK_BUSY"},
        {"op": "usage", "id": "2", "name": "live_set"},
        {"op": "usage", "id": "3", "name": "VLLM_API_KEY"},
        {"op": "usage", "id": "4", "search": "chunk"},
        {"op": "usage", "id": "5", "list": "methods"},
        {"op": "usage", "id": "6", "name": "no_such_thing"},
    ]))
    knob, meth, secret, search, methods, missing = replies
    assert set(knob["usage"]) >= {"can_be", "does"} and knob["usage"]["can_be"]["class"] == "live"
    assert knob["usage"]["can_be"]["current"] == 1648, "live value read from the owner process"
    assert set(meth["usage"]) >= {"accepts", "changes", "details"} and meth["usage"]["accepts"]["needs_key"]
    assert secret["usage"]["can_be"]["current"] == "<redacted>"
    assert any(m["name"] == "VLLM_ADAPTIVE_CHUNK_BUSY" for m in search["matches"])
    assert {"live_set", "restart_stage", "admin_restart", "model_load", "usage"} <= {m["name"] for m in methods["methods"]}
    assert missing["type"] == "error" and missing["code"] == "not_found"


def test_knobs_important_is_a_sorted_array():
    from vllm.entrypoints import tetnic_knobs as K
    door, port = _door()
    (rep,) = asyncio.run(_call(door, port, [{"op": "knobs_important", "id": "1"}]))
    assert rep["knobs"] == [n for n in K.IMPORTANT]
    assert rep["knobs"][0] == "--model"


# ------------------------------------------------------------------------------------------ knob catalogue
def test_catalogue_origin_ranges_and_importance_order():
    """Configuration UIs show tetnic vs vLLM, draw sliders from ranges, and list the important knobs first."""
    from vllm.entrypoints import tetnic_knobs as K
    cat = K.Registry().catalogue(applicable_only=False, limit=100_000)
    rows = {r["name"]: r for r in cat["knobs"]}
    assert cat["upstream_ref"], "tetnic_knobs_upstream.json must ship with the tree"
    assert rows["VLLM_KV_ZONES"]["origin"] == "tetnic" and rows["VLLM_ADAPTIVE_CHUNK_BUSY"]["origin"] == "tetnic"
    assert rows["--max-num-seqs"]["origin"] == "vllm" and rows["--kv-cache-dtype"]["origin"] == "vllm"
    assert rows["--max-num-seqs"]["range"] == {"min": 1, "step": 1}
    assert rows["VLLM_KV_ZONES_RECENT"]["range"]["min"] == 0
    assert rows["--kv-cache-dtype"]["type"] == "enum" and "fp8" in rows["--kv-cache-dtype"]["values"]
    assert rows["--gpu-memory-utilization"]["range"] == {"min": 0.05, "max": 0.99, "step": 0.01}
    ranked = [r["name"] for r in cat["knobs"] if r["rank"]]
    assert ranked == [n for n in K.IMPORTANT if n in rows], "important knobs come first, in curated order"
    assert cat["knobs"][0]["name"] == "--model"
    assert cat["counts"]["tetnic"] > 0 and cat["counts"]["vllm"] > 0


def test_catalogue_filters_by_model_facts_and_unknown_facts_hide_nothing():
    from vllm.entrypoints import tetnic_knobs as K
    r = K.Registry()
    everything = r.catalogue(limit=100_000)["total"]
    assert r.catalogue(facts={}, limit=100_000)["total"] == everything, "no facts -> nothing hidden"
    dense = r.catalogue(facts={"format": "safetensors", "moe": False, "hybrid": False, "mm": False, "spec": False,
                               "platform": "cuda", "gpu": "sm80", "tp": 1}, limit=100_000)
    names = {k["name"] for k in dense["knobs"]}
    assert dense["hidden_not_applicable"] > 0
    assert not any("GGUF" in n for n in names), "GGUF knobs hidden for a safetensors model"
    assert not any(n.startswith("VLLM_ROCM") for n in names), "ROCm knobs hidden on CUDA"
    assert not any("SM70" in n for n in names), "V100-only knobs hidden on sm80"
    assert "--speculative-config" in names, "an enabler stays visible so a draft can be added"
    assert "VLLM_KV_ZONES" in names and "--max-num-seqs" in names
    ours = r.catalogue(facts={"format": "gguf", "hybrid": True, "spec": True, "mm": True, "platform": "cuda",
                              "gpu": "sm70", "tp": 1}, limit=100_000)
    ours_names = {k["name"] for k in ours["knobs"]}
    assert any("SM70" in n for n in ours_names) and any("GGUF" in n for n in ours_names)
    shown_anyway = r.catalogue(facts={"format": "safetensors"}, applicable_only=False, limit=100_000)
    gguf_rows = [k for k in shown_anyway["knobs"] if "GGUF" in k["name"]]
    assert gguf_rows and all(k["applicable"] is False for k in gguf_rows)


def test_knob_catalogue_op_uses_request_facts_or_the_loaded_model():
    door, port = _door()
    by_request, loaded, search = asyncio.run(_call(door, port, [
        {"op": "knob_catalogue", "id": "1", "facts": {"format": "safetensors"}, "limit": 5},
        {"op": "knob_catalogue", "id": "2", "limit": 5},
        {"op": "knob_catalogue", "id": "3", "search": "kv zones", "applicable_only": False},
    ]))
    assert by_request["facts_source"] == "request" and len(by_request["knobs"]) == 5
    assert by_request["knobs"][0]["name"] == "--model" and "summary" in by_request["knobs"][0]
    assert loaded["facts_source"] == "loaded model"
    assert any(k["name"] == "VLLM_KV_ZONES" for k in search["knobs"]), "search covers summaries"


# ------------------------------------------------------------------------------------------ LIVE surface
def test_live_set_routes_to_owner_processes_and_door():
    eng = _Engine()
    door, port = _door(eng)
    k = _key(door)
    set_msg = {"op": "live_set", "id": "1", "admin_key": k, "audit": {"caller": "test"},
               "settings": {"VLLM_ADAPTIVE_CHUNK_BUSY": 1024, "VLLM_ADMISSION_HEADROOM_STEPS": "128",
                            "VLLM_TETNIC_IPC_DEFAULT_MAX_TOKENS": 512, "--max-num-seqs": 2}}
    (rep, got) = asyncio.run(_call(door, port, [set_msg, {"op": "live_get", "id": "2"}]))
    assert rep["type"] == "live_set", rep
    assert all(r["applied"] for r in rep["results"].values())
    assert eng.sched["busy"] == 1024
    assert eng.core["admission_headroom_steps"] == 128 and eng.core["max_num_active_seqs"] == 2
    assert door.cfg["default_max_tokens"] == 512
    assert rep["results"]["VLLM_ADAPTIVE_CHUNK_BUSY"]["old"] == 1648
    assert got["values"]["VLLM_ADMISSION_HEADROOM_STEPS"] == 128


def test_live_set_is_all_or_nothing_and_refuses_the_wrong_surface():
    eng = _Engine()
    door, port = _door(eng)
    k = _key(door)
    bad_mix, restart_knob, raised, nokey = asyncio.run(_call(door, port, [
        {"op": "live_set", "id": "1", "admin_key": k,
         "settings": {"VLLM_ADAPTIVE_CHUNK_BUSY": 900, "NOT_A_KNOB_AT_ALL": 1}},
        {"op": "live_set", "id": "2", "admin_key": k, "settings": {"--kv-cache-dtype": "fp8"}},
        {"op": "live_set", "id": "3", "admin_key": k, "settings": {"--max-num-seqs": 8}},
        {"op": "live_set", "id": "4", "settings": {"VLLM_ADAPTIVE_CHUNK_BUSY": 900}},
    ]))
    assert bad_mix["code"] == "not_found" and eng.sched["busy"] == 1648, "nothing applied when one key is bad"
    assert restart_knob["code"] == "refused" and "restart_stage" in restart_knob["message"]
    assert raised["code"] == "refused" and "start value" in raised["message"]
    assert nokey["code"] == "forbidden"


def test_default_kwargs_knob_reaches_the_template():
    eng = _Engine()
    args = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4096, model="/m/a.gguf", served_model_name=["s"],
                           default_chat_template_kwargs='{"reasoning_effort": "medium"}')
    door, port = _door(eng, args)
    k = _key(door)
    asyncio.run(_call(door, port, [
        {"op": "live_set", "id": "1", "admin_key": k, "settings": {"VLLM_TETNIC_IPC_APPLY_DEFAULT_KWARGS": True}},
        {"op": "tokenize", "id": "2", "messages": [{"role": "user", "content": "hi"}]},
        {"op": "tokenize", "id": "3", "messages": [{"role": "user", "content": "hi"}],
         "chat_template_kwargs": {"reasoning_effort": "low"}},
    ]))
    assert eng.tok.kwargs[-2] == {"reasoning_effort": "medium"}, "server default applied when the request has none"
    assert eng.tok.kwargs[-1] == {"reasoning_effort": "low"}, "the request's own key wins"


# ------------------------------------------------------------------------------------------ RESTART surface
def test_restart_stage_pending_unstage_and_apply_at_start(_state, monkeypatch):
    from vllm.entrypoints import tetnic_knobs as K
    door, port = _door()
    k = _key(door)
    staged, live_refused, pending, unstaged = asyncio.run(_call(door, port, [
        {"op": "restart_stage", "id": "1", "admin_key": k,
         "settings": {"--max-num-seqs": 2, "--kv-cache-dtype": "fp8", "VLLM_KV_ZONES_SEATS": 2}},
        {"op": "restart_stage", "id": "2", "admin_key": k, "settings": {"VLLM_ADAPTIVE_CHUNK_BUSY": 1}},
        {"op": "restart_pending", "id": "3"},
        {"op": "restart_unstage", "id": "4", "admin_key": k, "names": ["--kv-cache-dtype"]},
    ]))
    assert staged["staged"] == {"--max-num-seqs": 2, "--kv-cache-dtype": "fp8", "VLLM_KV_ZONES_SEATS": 2}
    assert live_refused["code"] == "refused" and "live_set" in live_refused["message"]
    assert pending["pending"]["--max-num-seqs"]["staged"] == 2
    assert unstaged["removed"] == ["--kv-cache-dtype"]
    assert (_state / "testengine.pending.json").exists()

    monkeypatch.delenv("VLLM_KV_ZONES_SEATS", raising=False)
    argv = K.apply_pending_at_start(["api_server", "--model", "/m/a.gguf", "--max-num-seqs", "4", "--x=1"])
    assert argv == ["api_server", "--model", "/m/a.gguf", "--x=1", "--max-num-seqs", "2"]
    assert os.environ["VLLM_KV_ZONES_SEATS"] == "2"
    assert not (_state / "testengine.pending.json").exists()
    assert json.loads((_state / "testengine.applied.json").read_text())["settings"]["--max-num-seqs"] == 2
    assert sys.argv == argv


def test_restart_pending_types_running_and_unstage_all_clears_meta(_state, monkeypatch):
    # 11-17 (found by the --rev smoke): `running` came back as the env string beside an int `staged`,
    # and staged_at/audit stayed set after the last unstage.
    monkeypatch.setenv("VLLM_KV_ZONES_SEATS", "2")
    door, port = _door()
    k = _key(door)
    _, pending, unstaged, after = asyncio.run(_call(door, port, [
        {"op": "restart_stage", "id": "1", "admin_key": k, "settings": {"VLLM_KV_ZONES_SEATS": 2},
         "audit": {"caller": "test", "reason": "types"}},
        {"op": "restart_pending", "id": "2"},
        {"op": "restart_unstage", "id": "3", "admin_key": k, "names": ["VLLM_KV_ZONES_SEATS"]},
        {"op": "restart_pending", "id": "4"},
    ]))
    row = pending["pending"]["VLLM_KV_ZONES_SEATS"]
    assert row["staged"] == 2 and row["running"] == 2 and type(row["running"]) is type(row["staged"])
    assert pending["staged_at"] is not None and pending["audit"]["caller"] == "test"
    assert unstaged["pending"] == {}
    assert after["pending"] == {} and after["staged_at"] is None and after["audit"] is None


# ------------------------------------------------------------------------------------------ lifecycle + models
def test_drain_refuses_new_chats_and_undrain_restores():
    door, port = _door()
    k = _key(door)
    drained, chat, undrained = asyncio.run(_call(door, port, [
        {"op": "admin_drain", "id": "1", "admin_key": k, "grace_ms": 100},
        {"op": "chat", "id": "2", "messages": [{"role": "user", "content": "hi"}], "sampling": {"max_tokens": 1}},
        {"op": "admin_undrain", "id": "3", "admin_key": k},
    ]))
    assert drained["drained"] is True
    assert chat["type"] == "error" and chat["code"] == "draining"
    assert undrained["state"] == "serving" and door.draining is False


def test_restart_without_unit_signals_self(monkeypatch):
    from vllm.entrypoints import tetnic_admin, tetnic_knobs
    monkeypatch.setattr(tetnic_knobs, "systemd_unit", lambda: None)
    sent = []
    monkeypatch.setattr(tetnic_admin.os, "kill", lambda pid, sig: sent.append(sig))
    door, port = _door()

    async def run():
        reps = await _call(door, port, [{"op": "admin_restart", "id": "1", "admin_key": door.admin_key,
                                         "after_idle": False}])
        await asyncio.wait_for(door.lifecycle_task, 5)
        return reps
    (rep,) = asyncio.run(run())
    assert rep["via"] == "SIGTERM" and sent, "restart fell back to SIGTERM (Restart=always brings it back)"


def test_models_discover_and_model_set_default(tmp_path):
    (tmp_path / "m").mkdir()
    gguf = tmp_path / "m" / "X-Q4.gguf"
    gguf.write_bytes(b"x" * 10)
    (tmp_path / "m" / "mmproj-X.gguf").write_bytes(b"x")
    door, port = _door()
    k = _key(door)
    disc, staged, missing = asyncio.run(_call(door, port, [
        {"op": "models_discover", "id": "1", "dir": str(tmp_path / "m")},
        {"op": "model_set_default", "id": "2", "admin_key": k, "model": str(gguf), "served_model_name": ["marvin"]},
        {"op": "model_set_default", "id": "3", "admin_key": k, "model": str(tmp_path / "nope.gguf")},
    ]))
    assert [m["path"] for m in disc["models"]] == [str(gguf)], "mmproj files are not models"
    assert staged["staged"]["--model"] == str(gguf) and staged["staged"]["--served-model-name"] == "marvin"
    assert missing["code"] == "not_found"


# ------------------------------------------------------------------------------------------ EngineCore setter
def test_enginecore_live_set_validates_and_applies():
    from vllm.v1.engine.core import EngineCore
    sched = SimpleNamespace(admission_headroom_steps=256, max_num_active_reqs=4, max_num_running_reqs=4,
                            max_num_scheduled_tokens=4096, scheduler_config=SimpleNamespace(
                                long_prefill_token_threshold=4096))
    core = SimpleNamespace(scheduler=sched, _TETNIC_LIVE=EngineCore._TETNIC_LIVE)
    out = EngineCore.tetnic_live_set(core, {"max_num_active_seqs": 2, "long_prefill_token_threshold": 1024})
    assert out["max_num_active_seqs"] == {"old": 4, "new": 2} and sched.max_num_active_reqs == 2
    assert sched.scheduler_config.long_prefill_token_threshold == 1024
    with pytest.raises(ValueError):
        EngineCore.tetnic_live_set(core, {"max_num_active_seqs": 8, "admission_headroom_steps": 1})
    assert sched.admission_headroom_steps == 256, "nothing applied when one value is out of range"
    with pytest.raises(ValueError):
        EngineCore.tetnic_live_set(core, {"max_num_scheduled_tokens": 9000})


def test_systemd_unit_from_user_and_system_cgroups(monkeypatch, tmp_path):
    """A user unit nests under user@UID.service: the innermost service is the engine's unit."""
    from vllm.entrypoints import tetnic_knobs as K
    cases = {
        "0::/user.slice/user-1001.slice/user@1001.service/app.slice/vllm-qwen38.service\n": "vllm-qwen38.service",
        "0::/system.slice/tetnic-nuc.service\n": "tetnic-nuc.service",
        "0::/user.slice/user-1001.slice/session-4.scope\n": None,
    }
    real = K.Path
    for text, want in cases.items():
        f = tmp_path / "cgroup"
        f.write_text(text)
        monkeypatch.setattr(K, "Path", lambda p, f=f: f if p == "/proc/self/cgroup" else real(p))
        assert K.systemd_unit() == want

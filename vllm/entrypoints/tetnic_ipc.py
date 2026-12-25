# SPDX-License-Identifier: Apache-2.0
"""tetnic IPC endpoint: a msgpack-over-ZMQ door into a running tetnic-vllm server, for clients that are not HTTP
(Java first). Enabled with VLLM_TETNIC_IPC_PORT=<port> (optional VLLM_TETNIC_IPC_HOST, default 127.0.0.1: clients
run on the same box as the engine, so the door is not reachable from the network unless a launch opts in).

It runs inside the API server process, next to the OpenAI HTTP server, and uses the same engine client: requests reach
the EngineCore over vLLM's own IPC (no HTTP, no OpenAI layer). Chat templating, tokenization and incremental
detokenization are the server's own.

Transport: ZMQ ROUTER bound at tcp://HOST:PORT; each client connects a DEALER (one per client thread is fine).
Every message is ONE frame holding a msgpack map. Requests carry "op" and a client-chosen "id" (string, unique per
client connection); every reply carries the same "id".

  {"op": "info", "id"}                       -> {"type": "info", model, max_model_len, think_start, think_end, eos}
  {"op": "seats", "id"}                      -> {"type": "seats", seats, running, waiting, free}   requests of every
                                                door and of HTTP, as of now; "free" = 0 while anybody waits
  {"op": "running", "id", "chat": <id of a chat>} -> {"type": "running", chat, running}   false = no frame of that chat
                                                will follow on this connection: it has ended, or an engine restart lost
                                                it. Answered after everything sent earlier on the same connection
  {"op": "chat", "id", "messages": [{"role", "content"}...], "sampling": {SamplingParams fields},
   "chat_template_kwargs": {...}}            -> {"type": "start", prompt_tokens, in_think}
                                                {"type": "delta", token_ids, text}...   (streamed, text keeps <think> tags)
                                                {"type": "done", finish_reason, completion_tokens}
   optional "idempotency_key": a second chat with a key that is still running -> error "duplicate" (any client)
                                                {"type": "done", finish_reason, completion_tokens, cached_tokens}
  {"op": "tokenize", "id", "messages" | "text", "chat_template_kwargs", "add_generation_prompt" (default true),
   "count_only" (default false)}             -> {"type": "tokens", count, token_ids}  (same template path as chat)
     with VLLM_TETNIC_IPC_PROGRESS_S=<s> (default 0 = off), a chat that has produced no content yet also gets
                                                {"type": "progress", computed, prompt, cached, elapsed_ms}
     at most every <s> seconds, sent when "computed" moved or 60 s passed (so a stuck prefill still says so).
     "computed" is up to one engine step stale (a step can take a minute on CPU prefill); -1 = not found.
  {"op": "abort", "id": <id of a running chat>} -> the chat ends with "done" (finish_reason "abort")
                                                no running chat with that id on this connection (already finished,
                                                never started, or another connection's): error "not_found", so an
                                                abort is never silently dropped (gitea #188)
  {"op": "utility", "id", "method", "args": [...]} -> {"type": "result", result}   (EngineCore method, allowlisted)
  {"op": "laya_capabilities", "id"}         -> {"type": "laya_capabilities", min_choices, max_choices,
                                                context_window_tokens, model, runner, max_pause_ms, backend}
  {"op": "laya_decide", "id", "context_state", "choices": [2..20 strings], "choice_criteria"?, "max_pause_ms"?}
                                             -> {"type": "laya", model, result: {index, choice, scores} | null,
                                                 pause_ms, phases_ms, borrowed_mib, lent_mib, restored_exact, ...}
     one round at a time: a second caller gets error "busy" at once (retry; the tool is idempotent). The engine does
     not step during a round (a paused consensus member): the server's VLLM_TETNIC_LAYA_MAX_PAUSE_MS bounds it and
     the round refuses ("no_vram", "too_slow") rather than overrun. No real Laya weights: error "model_absent"
     (model: false) - never a made-up decision. vllm/v1/worker/tetnic_laya.py has the details.
  {"op": <admin method>, "id", ...}         -> {"type": <method>, "id", ...}   knobs, usage, live/restart surfaces,
                                                drain, restart, stop, models (vllm/entrypoints/tetnic_admin.py METHODS;
                                                ask {"op": "usage", "list": "methods"})
  any failure                                -> {"type": "error", "code", "message"}

Error codes ("code" on error frames; "message" is detail for logs, not for parsing):
  bad_request   the request itself is wrong: template rejected the messages, prompt too long, bad sampling field,
                unknown op, malformed frame
  forbidden     utility method not in the allowlist
  duplicate     a chat with this id (same connection) or this idempotency_key (any connection) is still running
  not_found     abort: no running chat with that id on this connection (nothing was aborted)
  engine_gone   the engine is dead or shutting down; reconnect / retry later
  draining      the engine is draining for an admin restart/stop: no new chats (admin API, tetnic_admin.py)
  refused       admin: the change is not allowed as asked (wrong surface, live_down raised, ...)
  busy          laya_decide: a Laya round is already running (one at a time; retry); says which and for how long
  timeout       laya_decide: the round passed VLLM_TETNIC_LAYA_DOOR_DEADLINE_S (default 30); it is still running and
                the door stays busy until it returns (a round between engine steps cannot be cancelled)
  no_vram       laya_decide: not enough memory from the cheap rungs (free + lendable); the ladder stops there
  too_slow      laya_decide: the round's estimated pause exceeds the ceiling (decided before anything is lent)
  model_absent  laya_decide: no Laya runner with weights is configured (capabilities report model: false)
  internal      anything else (the server logs the traceback)
An aborted chat is not an error: it ends with "done", finish_reason "abort". "overloaded" is reserved (the engine
queues instead of refusing today, so it is never sent yet).
"cached_tokens" (done): prompt tokens served from the prefix cache; -1 = the engine did not report it, 0 = no hit.
Hits come in whole KV blocks (block size is per model: hybrid models pad it to the mamba page, e.g. 1056 tokens).

"protocol": wire version (info and start frames; additive changes keep the number, breaking ones raise it).
"max_tokens" / "max_tokens_clamped" (start): the limit actually applied, and whether it was cut to fit max_model_len
minus the prompt. "max_tokens_defaulted" (start): the chat sent no max_tokens and VLLM_TETNIC_IPC_DEFAULT_MAX_TOKENS
(default 0 = off: the limit is all the room left) supplied it.
Client gone (gitea #188 D1): with VLLM_TETNIC_IPC_ABORT_ON_DISCONNECT=1 (default) the door's ROUTER socket refuses
frames for a peer that has disconnected (ZMQ_ROUTER_MANDATORY -> EHOSTUNREACH) instead of dropping them silently, and
the chat that frame belonged to is aborted in the engine at once. The next delta finds out during decode; during a
prefill nothing is sent, so a gone client is only noticed at the next progress frame (VLLM_TETNIC_IPC_PROGRESS_S). "chat_template_kwargs" (start): the kwargs the request passed to the template.
"in_think": the prompt already ends inside a thinking block (templates that open <think> themselves), so the stream
starts with reasoning and only "</think>" will appear. Method list and safety classes: tetnic repo
VLLM-METHODS-FOR-JAVA.md; the allowlist below is its read + control classes for the EngineCore.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid

import msgspec
import zmq
import zmq.asyncio

from vllm.entrypoints.tetnic_dialects import DIALECTS
from vllm.logger import init_logger
from vllm.sampling_params import RequestOutputKind, SamplingParams

logger = init_logger(__name__)

# How long the door waits for a Laya round before answering "timeout". The round is NOT cancelled (a utility running
# between engine steps cannot be), so the door stays busy until it really returns -- a timeout is an honest "still
# running", never a release. 0 = wait as long as it takes.
LAYA_DOOR_DEADLINE_S = float(os.environ.get("VLLM_TETNIC_LAYA_DOOR_DEADLINE_S", "30"))

# Prefill progress frames for chats with no content yet (gitea #188). 0 = off.
PROGRESS_S = float(os.environ.get("VLLM_TETNIC_IPC_PROGRESS_S", "0"))
PROGRESS_RESEND_S = 60.0  # resend an unchanged "computed" this often, so a stalled prefill keeps saying so

# Abort a chat in the engine when its client is gone (gitea #188 D1: before this the ROUTER dropped the frames of a
# disconnected client silently, so its request kept prefilling/decoding for nobody and starved every live turn).
ABORT_ON_DISCONNECT = os.environ.get("VLLM_TETNIC_IPC_ABORT_ON_DISCONNECT", "1") == "1"

# max_tokens for a chat that sends none (0 = off: all the room left in max_model_len, the pre-11-13 behaviour).
DEFAULT_MAX_TOKENS = int(os.environ.get("VLLM_TETNIC_IPC_DEFAULT_MAX_TOKENS", "0"))

UTILITY_ALLOWLIST = {
    # read
    "get_kv_cache_group_metadata", "get_supported_tasks", "get_weight_version", "has_work", "is_running",
    "is_scheduler_paused", "is_sleeping", "list_loras", "tetnic_list_blocks", "tetnic_extract_blocks",
    # control
    "pause_scheduler", "resume_scheduler", "tetnic_scheduler", "reset_prefix_cache", "reset_mm_cache",
    "reset_encoder_cache", "add_lora", "remove_lora", "pin_lora", "set_weight_version", "profile",
    "capture_iteration_details", "tetnic_insert_blocks",
}


# Control utilities (pause/resume, cache resets, LoRA, weight version, block insert) need the door admin key when this
# is 1 (I-14). Default 0 until the member sends the key: it already calls reset_prefix_cache, set_weight_version and
# tetnic_scheduler.
UTILITY_REQUIRE_KEY = os.environ.get("VLLM_TETNIC_IPC_UTILITY_REQUIRE_KEY", "0") == "1"
UTILITY_CONTROL = {
    "pause_scheduler", "resume_scheduler", "reset_prefix_cache", "reset_mm_cache", "reset_encoder_cache", "add_lora",
    "remove_lora", "pin_lora", "set_weight_version", "profile", "capture_iteration_details", "tetnic_insert_blocks",
}

PROTOCOL = 1   # additive changes (error codes, tokenize, idempotency_key, cached_tokens) keep 1


class PeerGone(Exception):
    """A frame could not be routed: the client that should receive it has disconnected (ABORT_ON_DISCONNECT)."""


class IpcError(Exception):
    """A failure with a stable wire code (see the module docstring)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def error_code(e: BaseException) -> str:
    """Map an exception to a wire error code."""
    if isinstance(e, IpcError):
        return e.code
    from vllm.entrypoints.tetnic_admin import AdminError  # noqa: PLC0415
    if isinstance(e, AdminError):
        return e.code
    from vllm.v1.engine.exceptions import EngineDeadError  # noqa: PLC0415
    if isinstance(e, EngineDeadError) or isinstance(e, (asyncio.CancelledError, ConnectionError)):
        return "engine_gone"
    if isinstance(e, PermissionError):
        return "forbidden"
    try:
        from jinja2 import TemplateError  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        TemplateError = ()  # type: ignore[assignment]
    if isinstance(e, (ValueError, TypeError, KeyError, TemplateError)):
        return "bad_request"
    return "internal"


class TetnicIpcServer:
    def __init__(self, engine_client, host: str, port: int, args=None):
        from vllm.entrypoints import tetnic_admin  # noqa: PLC0415

        self.engine = engine_client
        self.args = args
        self.registry = None  # tetnic_knobs.Registry, built on the first admin call
        self.draining = False
        self.lifecycle_task = None
        self.started_at = time.time()
        self.admin_key = tetnic_admin.load_admin_key()
        try:
            default_kwargs = json.loads(getattr(args, "default_chat_template_kwargs", None) or "{}") \
                if isinstance(getattr(args, "default_chat_template_kwargs", None), str) \
                else dict(getattr(args, "default_chat_template_kwargs", None) or {})
        except (TypeError, ValueError):
            default_kwargs = {}
        # LIVE door knobs (tetnic_knobs LIVE_SPECS "door:<key>"); start values from the environment.
        self.cfg = {"default_max_tokens": DEFAULT_MAX_TOKENS, "progress_s": PROGRESS_S,
                    "abort_on_disconnect": ABORT_ON_DISCONNECT, "default_kwargs": default_kwargs,
                    "apply_default_kwargs": os.environ.get("VLLM_TETNIC_IPC_APPLY_DEFAULT_KWARGS", "0") == "1",
                    "span_splice": os.environ.get("VLLM_TETNIC_SPAN_SPLICE", "0") == "1",
                    "span_audit": os.environ.get("VLLM_TETNIC_SPAN_AUDIT", "1") == "1"}
        self.addr = f"tcp://{host}:{port}"
        self.ctx = zmq.asyncio.Context.instance()
        self.sock = self.ctx.socket(zmq.ROUTER)
        self.sock.setsockopt(zmq.ROUTER_HANDOVER, 1)
        if ABORT_ON_DISCONNECT:
            self.sock.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.sock.bind(self.addr)
        logger.info("tetnic IPC admin: key file %s, %d admin methods", tetnic_admin.KEY_FILE, len(tetnic_admin.METHODS))
        self.send_lock = asyncio.Lock()
        self.enc, self.dec = msgspec.msgpack.Encoder(), msgspec.msgpack.Decoder()
        self.running: dict[tuple[bytes, str], str] = {}   # (client, client id) -> engine request id
        self.keys: dict[str, str] = {}   # idempotency_key -> engine request id (while running)
        self.tasks: set[asyncio.Task] = set()
        self.laya_busy = False  # one Laya round at a time (laya_decide); cleared only when the round returns
        self.laya_round: tuple[str, float] | None = None  # (request id, monotonic start) of the round in flight
        tok = engine_client.get_tokenizer()
        self.tok = tok
        ids = lambda s: (lambda i: i if isinstance(i, int) and i != getattr(tok, "unk_token_id", None) else -1)(
            tok.convert_tokens_to_ids(s))
        self.dialect = DIALECTS.get(engine_client.model_config.hf_config.model_type)
        marks = self.dialect(tok) if self.dialect else None
        self.think_start, self.think_end = (marks.think_start, marks.think_end) if marks else (ids("<think>"), ids("</think>"))
        # Assistant token-span cache (tetnic_span_cache.py; 1Cat #1559 intent): audit on, splice off by default.
        self.spans = None
        try:
            from vllm.entrypoints.tetnic_span_cache import AssistantSpanCache  # noqa: PLC0415
            self.spans = AssistantSpanCache(tok, engine_client.model_config.max_model_len)
            logger.info("tetnic span cache: audit=%s splice=%s entries=%d", self.spans.audit, self.spans.splice,
                        self.spans.max_entries)
        except Exception as e:  # noqa: BLE001  the cache is an optimisation; the door must start without it
            logger.warning("tetnic span cache unavailable: %r", e)

    def set_cfg(self, key: str, value) -> None:
        """Apply a LIVE door knob (tetnic_admin live_set)."""
        if key not in self.cfg:
            raise KeyError(key)
        if key == "abort_on_disconnect":
            self.sock.setsockopt(zmq.ROUTER_MANDATORY, 1 if value else 0)
        if key in ("span_splice", "span_audit") and getattr(self, "spans", None) is not None:
            setattr(self.spans, key.split("_", 1)[1], bool(value))
            self.spans.enabled = (self.spans.audit or self.spans.splice) and self.spans.im_end is not None
        old, self.cfg[key] = self.cfg[key], value
        logger.info("tetnic IPC: live knob %s %r -> %r", key, old, value)

    def _ends_in_think(self, ids: list[int]) -> bool:
        """The prompt leaves the model inside a thinking block: the last <think> comes after the last </think>
        (a template that pre-closes the block, e.g. thinking off, ends outside it)."""
        if self.dialect or self.think_start < 0:  # a dialect opens thinking with a frame of its own
            return False
        last_start = max((i for i in range(len(ids) - 1, -1, -1) if ids[i] == self.think_start), default=-1)
        last_end = max((i for i in range(len(ids) - 1, -1, -1) if ids[i] == self.think_end), default=-1) \
            if self.think_end >= 0 else -1
        return last_start > last_end

    def _laya_finished(self, fut: asyncio.Future, held: tuple[str, float]):
        """The ONLY place laya_busy is cleared: when the engine has really returned the round (answer, refusal or
        error). One log line per round: wall time at the door vs the round's own pause; the difference is time spent
        waiting for the engine to reach a step boundary (queued behind a step) plus transport."""
        rid, t0 = held
        wall = (time.monotonic() - t0) * 1000
        if self.laya_round == held:
            self.laya_busy, self.laya_round = False, None
        if fut.cancelled():
            logger.warning("tetnic Laya round %s: cancelled at the door after %.0f ms", rid, wall)
            return
        if fut.exception() is not None:
            logger.warning("tetnic Laya round %s: failed after %.0f ms: %s", rid, wall, fut.exception())
            return
        out = fut.result() or {}
        pause = out.get("pause_ms")
        res = out.get("result") or {}
        est = out.get("estimate") or {}
        logger.info("tetnic Laya round %s: %s wall %.0f ms, pause %s ms, waited %s ms, checkpoint %s, "
                    "state %s tokens, %s choices%s", rid, "ok" if out.get("ok") else "refused " + str(out.get("code")),
                    wall, pause, "%.0f" % (wall - pause) if isinstance(pause, (int, float)) else "?",
                    res.get("checkpoint") or est.get("checkpoint"), est.get("state_tokens"), est.get("options"),
                    " (LATE: the caller was already told timeout)" if wall > LAYA_DOOR_DEADLINE_S * 1000 > 0 else "")

    async def send(self, client: tuple[bytes, ...], msg: dict):
        # client = every routing frame the request arrived with (ROUTER identity, plus the empty delimiter a REQ or
        # REQ-style DEALER client adds); replying with the same envelope reaches DEALER and REQ clients alike.
        async with self.send_lock:
            try:
                await self.sock.send_multipart([*client, self.enc.encode(msg)])
            except zmq.ZMQError as e:
                if e.errno == zmq.EHOSTUNREACH:
                    raise PeerGone(f"client gone; {msg.get('type')} frame for {msg.get('id')!r} not delivered") from None
                raise

    async def serve(self):
        logger.info("tetnic IPC endpoint listening on %s", self.addr)
        # tetnic fix 2026-11-09: nothing a client sends may end this loop. It used to unpack exactly two frames, so
        # one message with an extra frame (a REQ-style empty delimiter, as Java ZeroMQ clients send) raised here,
        # the serve task died without a log line, the port stayed bound and every later request on every op
        # waited forever (seen on amd5900: laya_decide "hangs", a Java client gets no laya_capabilities reply).
        while True:
            frames = await self.sock.recv_multipart()
            try:
                if len(frames) < 2:
                    logger.warning("tetnic IPC: dropped a message with %d frame(s)", len(frames))
                    continue
                client, frame = tuple(frames[:-1]), frames[-1]
                try:
                    req = self.dec.decode(frame)
                    if not isinstance(req, dict):
                        raise TypeError(f"expected a map, got {type(req).__name__}")
                except Exception as e:  # noqa: BLE001
                    await self.send(client, {"type": "error", "id": None, "code": "bad_request",
                                             "message": f"bad message: {e}"})
                    continue
                t = asyncio.create_task(self.handle(client, req))
                self.tasks.add(t)
                t.add_done_callback(self.tasks.discard)
            except Exception:  # noqa: BLE001
                logger.exception("tetnic IPC: message handling failed; the endpoint keeps serving")

    async def handle(self, client: tuple[bytes, ...], req: dict):
        rid = req.get("id")
        try:
            op = req.get("op")
            if op == "info":
                mc = self.engine.model_config
                await self.send(client, {"type": "info", "id": rid, "model": mc.served_model_name,
                                         "max_model_len": mc.max_model_len, "protocol": PROTOCOL, "think_start": self.think_start,
                                         "think_end": self.think_end, "eos": self.tok.eos_token_id})
            elif op == "seats":
                seats = self.engine.vllm_config.scheduler_config.max_num_seqs
                held = self.engine.output_processor.get_num_unfinished_requests()
                await self.send(client, {"type": "seats", "id": rid, "seats": seats, "running": min(held, seats),
                                         "waiting": max(held - seats, 0), "free": max(seats - held, 0)})
            elif op == "running":
                chat = str(req.get("chat"))
                await self.send(client, {"type": "running", "id": rid, "chat": chat,
                                         "running": (client, chat) in self.running})
            elif op == "chat":
                await self.chat(client, req)
            elif op == "tokenize":
                ids = self._prompt_ids(req)
                await self.send(client, {"type": "tokens", "id": rid, "count": len(ids),
                                         "token_ids": None if req.get("count_only") else ids})
            elif op == "abort":
                eng = self.running.get((client, str(rid)))
                if eng:
                    logger.info("tetnic IPC: abort of chat %r -> engine request %s", rid, eng)
                    await self.engine.abort(eng)
                else:
                    logger.warning("tetnic IPC: abort of chat %r ignored: no running chat with that id on this "
                                   "connection", rid)
                    raise IpcError("not_found", f"abort: no running chat {rid!r} on this connection")
            elif op == "laya_capabilities":
                caps = await self.engine.engine_core.call_utility_async("tetnic_laya_capabilities")
                await self.send(client, {"type": "laya_capabilities", "id": rid, **caps})
            elif op == "laya_decide":
                # Validate BEFORE touching the engine. A malformed request must be rejected in milliseconds;
                # routing it into a round means a bad request pays the pause cost, and if the round itself is
                # unhealthy the caller never receives the rejection at all. The 2..20 bound is a real cliff,
                # not a preference: options share a fixed head_max_len token budget, so too many options make
                # their text indistinguishable. Reject, never truncate -- a decision over candidates the
                # caller did not offer is worse than no decision.
                _ch = req.get("choices")
                if not isinstance(_ch, list):
                    raise IpcError("bad_request", "choices must be a list of strings")
                if not (2 <= len(_ch) <= 20):
                    raise IpcError("bad_request",
                                   f"choices must number 2..20, got {len(_ch)} -- rejected, not truncated")
                if self.laya_busy:  # fail fast: a queue held while the engine is paused is the wrong shape
                    held_id, held_t0 = self.laya_round or ("?", time.monotonic())
                    age = (time.monotonic() - held_t0) * 1000
                    raise IpcError("busy", f"a Laya round is already running ({held_id}, {age:.0f} ms so far)")
                body = {k: req.get(k) for k in ("context_state", "choices", "choice_criteria", "max_pause_ms",
                                                "probe_vram_mib", "probe_ms", "checkpoint")}
                self.laya_busy, self.laya_round = True, (str(rid), time.monotonic())
                fut = asyncio.ensure_future(self.engine.engine_core.call_utility_async("tetnic_laya_round", body))
                fut.add_done_callback(lambda f, r=self.laya_round: self._laya_finished(f, r))
                try:
                    if LAYA_DOOR_DEADLINE_S > 0:
                        out = await asyncio.wait_for(asyncio.shield(fut), LAYA_DOOR_DEADLINE_S)
                    else:
                        out = await fut
                except asyncio.TimeoutError:
                    raise IpcError("timeout", f"Laya round {rid} still running after {LAYA_DOOR_DEADLINE_S:g} s; "
                                              "it cannot be cancelled, so the door stays busy until it "
                                              "returns") from None
                if not out.get("ok"):
                    raise IpcError(out.get("code", "internal"), out.get("message", "Laya round failed"))
                out.pop("ok", None)
                await self.send(client, {"type": "laya", "id": rid, **out})
            elif op in self._admin_methods():
                from vllm.entrypoints import tetnic_admin  # noqa: PLC0415
                result = await tetnic_admin.dispatch(self, op, req)
                await self.send(client, {"type": op, "id": rid, **result})
            elif op == "utility":
                method = req.get("method")
                if method not in UTILITY_ALLOWLIST:
                    raise IpcError("forbidden", f"method {method!r} is not in the IPC allowlist")
                if UTILITY_REQUIRE_KEY and (method in UTILITY_CONTROL
                                            or (method == "tetnic_scheduler" and req.get("args"))):
                    import hmac  # noqa: PLC0415
                    if not hmac.compare_digest(str(req.get("admin_key") or ""), self.admin_key):
                        raise IpcError("forbidden", f"utility {method!r} needs the door admin key")
                result = await self.engine.engine_core.call_utility_async(method, *req.get("args", []))
                await self.send(client, {"type": "result", "id": rid, "result": result})
            else:
                raise IpcError("bad_request", f"unknown op {op!r}")
        except PeerGone as e:
            logger.info("tetnic IPC request %s: %s", rid, e)
        except Exception as e:  # noqa: BLE001
            code = error_code(e)
            if code == "internal":
                logger.exception("tetnic IPC request %s failed", rid)
            else:
                logger.warning("tetnic IPC request %s failed (%s): %s", rid, code, e)
            try:
                await self.send(client, {"type": "error", "id": rid, "code": code,
                                         "message": f"{type(e).__name__}: {e}"})
            except PeerGone:
                logger.info("tetnic IPC request %s: client gone before its error frame", rid)

    @staticmethod
    def _admin_methods():
        from vllm.entrypoints.tetnic_admin import METHODS  # noqa: PLC0415
        return METHODS

    def _prompt_ids(self, req: dict) -> list[int]:
        """Token ids for a request: chat template over "messages" (as chat does), or plain "text"."""
        if req.get("messages") is not None:
            kwargs = dict(req.get("chat_template_kwargs") or {})
            if self.cfg["apply_default_kwargs"] and self.cfg["default_kwargs"]:
                kwargs = {**self.cfg["default_kwargs"], **kwargs}   # I-15: the request's own keys win
            messages = req["messages"]
            if self.dialect:
                kwargs, messages = self.dialect.template_kwargs(kwargs), self.dialect.messages(messages)
            req["_render_kwargs"] = kwargs
            ids = self.tok.apply_chat_template(messages, tokenize=True,
                                               add_generation_prompt=req.get("add_generation_prompt", True),
                                               **kwargs)
            if hasattr(ids, "keys") and "input_ids" in ids:
                ids = ids["input_ids"]
            return list(ids)
        if isinstance(req.get("text"), str):
            return list(self.tok.encode(req["text"], add_special_tokens=False))
        raise IpcError("bad_request", 'need "messages" or "text"')

    async def _progress(self, client: tuple[bytes, ...], rid: str, eng_id: str, n_prompt: int, t0: float,
                        content: asyncio.Event):
        """Send "progress" frames until the chat produces content (see the module docstring)."""
        last, last_t = None, 0.0
        while not content.is_set():
            try:
                await asyncio.wait_for(content.wait(), self.cfg["progress_s"] or 1.0)
                return
            except asyncio.TimeoutError:
                pass
            try:
                table = await self.engine.engine_core.call_utility_async("tetnic_prefill_progress")
            except Exception as e:  # noqa: BLE001  progress is advisory; never fail the chat over it
                logger.warning("tetnic IPC: progress for chat %r unavailable, stopping its progress frames: %r",
                               rid, e)
                return
            if content.is_set():
                return
            row = next((v for k, v in table.items() if k == eng_id or k.startswith(eng_id + "-")), None)
            computed, cached = (int(row[0]), int(row[2])) if row else (-1, -1)
            now = time.monotonic()
            if computed != last or now - last_t >= PROGRESS_RESEND_S:
                try:
                    await self.send(client, {"type": "progress", "id": rid, "computed": computed,
                                             "prompt": n_prompt, "cached": cached,
                                             "elapsed_ms": int((now - t0) * 1000)})
                except PeerGone:
                    logger.warning("tetnic IPC: client of chat %r is gone during prefill (%d/%d computed); "
                                   "aborting engine request %s", rid, computed, n_prompt, eng_id)
                    await self.engine.abort(eng_id)
                    return
                last, last_t = computed, now

    async def chat(self, client: tuple[bytes, ...], req: dict):
        rid = str(req["id"])
        if self.draining:
            raise IpcError("draining", "this engine is draining for a restart or stop; retry on another engine "
                                       "or after it is back")
        key = req.get("idempotency_key")
        if (client, rid) in self.running:
            raise IpcError("duplicate", f"chat id {rid!r} is already running on this connection")
        if key is not None and str(key) in self.keys:
            raise IpcError("duplicate", f"idempotency_key {key!r} is already running")
        mc = self.engine.model_config
        ids = self._prompt_ids(req)
        spans_on = self.spans is not None and req.get("messages") is not None and \
            req.get("add_generation_prompt", True)
        if spans_on:
            try:
                sres = self.spans.apply(ids)
                if sres.checked:
                    logger.info("tetnic span: chat %r %d recorded assistant spans in history, %d re-rendered "
                                "differently (first at token %d of %d), %d spliced%s", rid, sres.checked,
                                sres.differed, sres.first_diff, len(ids), sres.spliced,
                                f"; {sres.detail}" if sres.detail else "")
                ids = sres.ids
            except Exception as e:  # noqa: BLE001
                logger.warning("tetnic span: apply failed for chat %r, prompt unchanged: %r", rid, e)
        room = mc.max_model_len - len(ids)
        if room <= 0:
            raise IpcError("bad_request", f"prompt has {len(ids)} tokens; max_model_len is {mc.max_model_len}")
        # A new model starts with its maker's sampling defaults, as over HTTP; the request's own values win.
        sampling = {**(mc.get_diff_sampling_param() if self.dialect else {}), **(req.get("sampling") or {})}
        no_max_key = "max_tokens" not in sampling
        sampling.setdefault("skip_special_tokens", False)   # keep <think> / </think> in the text
        sp = SamplingParams(**sampling)
        sp.output_kind = RequestOutputKind.DELTA
        dmax = int(self.cfg["default_max_tokens"] or 0)
        defaulted = sp.max_tokens is None and dmax > 0
        if defaulted:
            sp.max_tokens = dmax
        clamped = sp.max_tokens is not None and sp.max_tokens > room
        if sp.max_tokens is None or sp.max_tokens > room:
            sp.max_tokens = room
        if no_max_key:
            # Not an error (vLLM's SamplingParams default applies), but a silently short answer looks like a terse
            # model, so say so with the caller (gitea #188, Prax's ask).
            logger.warning("tetnic IPC: chat %r from client %s sent no max_tokens; SamplingParams default %s applies",
                           rid, client[0].hex() if client and isinstance(client[0], bytes) else client, sp.max_tokens)
        in_think = self._ends_in_think(ids)
        eng_id = f"tetnic-ipc-{uuid.uuid4().hex}"
        self.running[(client, rid)] = eng_id
        if key is not None:
            self.keys[str(key)] = eng_id
        n, finish, cached, gone = 0, None, None, False
        out_ids: list[int] = []
        content = asyncio.Event()
        dialect = self.dialect(self.tok) if self.dialect else None
        prog = None
        gen = None
        try:
            await self.send(client, {"type": "start", "id": rid, "prompt_tokens": len(ids), "in_think": in_think,
                                     "protocol": PROTOCOL, "max_tokens": sp.max_tokens,
                                     "max_tokens_clamped": clamped, "max_tokens_defaulted": defaulted,
                                     "chat_template_kwargs": req.get("chat_template_kwargs") or {}})
            prog = (asyncio.create_task(self._progress(client, rid, eng_id, len(ids), time.monotonic(), content))
                    if self.cfg["progress_s"] > 0 else None)
            gen = self.engine.generate({"prompt_token_ids": ids}, sp, eng_id)
            async for out in gen:
                c = out.outputs[0]
                if c.token_ids or c.text:
                    content.set()
                    n += len(c.token_ids)
                    if spans_on:
                        out_ids.extend(c.token_ids)
                frames = [(list(c.token_ids), c.text)] if c.token_ids or c.text else []
                if dialect is not None:
                    frames = dialect.feed(c.text, list(c.token_ids), out.finished)
                for frame_ids, text in frames:
                    await self.send(client, {"type": "delta", "id": rid, "token_ids": frame_ids, "text": text})
                if out.finished:
                    finish = c.finish_reason
                    # vLLM already computes this per request (RequestOutput.num_cached_tokens) and reports it on
                    # its own OpenAI endpoint when --enable-prompt-tokens-details is set. The door was simply not
                    # forwarding it, which left clients unable to tell "no cache hits" from "not reported".
                    cached = getattr(out, "num_cached_tokens", None)
        except PeerGone:
            gone = True
            logger.warning("tetnic IPC: client of chat %r is gone after %d tokens; aborting engine request %s",
                           rid, n, eng_id)
            await self.engine.abort(eng_id)
        finally:
            content.set()
            if prog is not None:
                prog.cancel()
            if gen is not None:
                await gen.aclose()
            self.running.pop((client, rid), None)
            if key is not None:
                self.keys.pop(str(key), None)
        if gone:
            return
        if spans_on and finish == "stop":
            try:
                self.spans.record(ids, out_ids, req.get("_render_kwargs") or {}, finish)
            except Exception as e:  # noqa: BLE001
                logger.warning("tetnic span: record failed for chat %r: %r", rid, e)
        try:
            await self.send(client, {"type": "done", "id": rid, "finish_reason": finish or "abort",
                                     "completion_tokens": n,
                                     # -1 means "the engine did not say", which is NOT the same as 0 cache hits.
                                     "cached_tokens": -1 if cached is None else int(cached)})
        except PeerGone:
            logger.info("tetnic IPC: client of chat %r gone before its done frame (%s)", rid, finish or "abort")


def maybe_start(engine_client, args=None) -> asyncio.Task | None:
    port = os.environ.get("VLLM_TETNIC_IPC_PORT")
    if not port:
        return None
    server = TetnicIpcServer(engine_client, os.environ.get("VLLM_TETNIC_IPC_HOST", "127.0.0.1"), int(port), args)
    task = asyncio.create_task(server.serve())

    def _ended(t: asyncio.Task) -> None:  # the door must never go quiet without saying so
        if t.cancelled():
            logger.info("tetnic IPC endpoint stopped (cancelled)")
        elif t.exception() is not None:
            logger.error("tetnic IPC endpoint DIED; IPC requests will not be answered until restart",
                         exc_info=t.exception())

    task.add_done_callback(_ended)
    return task

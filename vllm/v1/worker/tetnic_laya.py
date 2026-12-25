# SPDX-License-Identifier: Apache-2.0
"""Laya rounds inside tetnic-vllm (tetnic, 2026-11-02; brief: hal ~/Documents/LAYA-IPC-BRIEF-for-claude.md).

A model that is mid-inference asks, through the LayaRoute tool, "which of these N candidates?". The answer comes from
a small non-autoregressive classifier (Laya) that runs in THIS process, in the worker's CUDA context, in VRAM borrowed
from the main model for the length of one round:

  1. the round runs as an EngineCore utility, i.e. between scheduler steps: no request is mid-step, the scheduler
     does not step until it returns (that IS the pause; nothing is aborted, no KV moves)
  2. make space, cheapest rungs only: (a) the caching allocator's free blocks in this process (reserved but
     unallocated, plus what the device has free); (b) the model's own lendable VRAM (Flash-Next: expert-cache
     segments, store.lend) - with a snapshot of who owned each slot
  3. refuse instead of going deeper: no KV eviction, no weight offload. Not enough after (b) -> "no_vram"; the
     estimated pause (restore copy at H2D_GBPS + the runner's estimate) over the ceiling -> "too_slow", decided
     BEFORE anything is lent
  4. run the round (the runner uploads / uses its weights in the borrowed space)
  5. give it back: the SAME experts into the SAME slots (store.restore(exact=snapshot)), so a paused request
     resumes on the residency it had (Flash-Next decode reads resident experts on the GPU and the rest on the CPU:
     another residency would change the numerics); then check it: slot owners equal -> restored_exact
  6. report: result, pause and phase times, bytes borrowed

A pause is a stalled consensus member on a tetnic: the ceiling (VLLM_TETNIC_LAYA_MAX_PAUSE_MS) is a hard bound set by
the group's epoch / timeout tolerance, not by user latency. The ladder refuses past it rather than overrunning.

Honesty contract: no real Laya weights exist yet. Without a configured runner a round returns error "model_absent"
and capabilities report model: false. The "probe" runner exercises the whole round with real allocations and kernels
to measure it, and NEVER returns a choice. A real runner reports model: true only when it holds real weights.

Knobs:
  VLLM_TETNIC_LAYA_RUNNER        "" (none: model_absent) | "probe" | "package.module:Class" (a real runner)
  VLLM_TETNIC_LAYA_WEIGHTS       Laya's weights directory, passed to the runner as weights_dir (default ~/models/laya)
  VLLM_TETNIC_LAYA_MAX_PAUSE_MS  absolute cap for one round's pause (default 250)
  VLLM_TETNIC_LAYA_PAUSE_FACTOR  a round's ceiling = runner's est_ms x this (default 1.5): one inference, nothing more
  VLLM_TETNIC_LAYA_PAUSE_FLOOR_MS  lowest ceiling (default 10, timing noise)
  VLLM_TETNIC_LAYA_RESERVE_MIB   "auto" (default): the runner's vram_bytes set aside once, at warm-up / first round;
                                 a number = MiB; 0 = borrow per round
  VLLM_TETNIC_LAYA_VRAM_MIB      VRAM a round borrows when the runner does not say (default 1536, the design's
                                 "< 1.5 GB dedicated")
  VLLM_TETNIC_LAYA_H2D_GBPS      host->device rate used to estimate the restore copy (default 10)
  VLLM_TETNIC_LAYA_ALLOW_TRUNCATED  1 = answer over a state the runner cuts to fit (default 0: refuse "truncated")
  VLLM_TETNIC_LAYA_PRELOAD       1 (default when a runner is set): build + warm the runner and the reserve at engine
                                 start, so no request pays the load (seconds) inside the engine

A real runner: a class (constructor may take weights_dir=) with attributes `real` (True only with real weights),
`vram_bytes` (memory per round), `est_ms` (expected run time), and
`decide(context_state, choices, choice_criteria, device, workspace=None) -> {"index", "scores"}` (workspace: the
reserved uint8 buffer in reserve mode, else None), and optionally `warm(device)` (one-time start-up, called at
warm-up so it stays out of the first round's pause). LAYA.md at the repo root has the setup.
"""

from __future__ import annotations

import importlib
import math
import os
import traceback
import threading
import time

import torch

MIN_CHOICES, MAX_CHOICES = 2, 20  # LayaRoute's signed contract: fixed masking slots; over 20 is rejected
CONTEXT_WINDOW = {"low": 192, "high": 256, "verified": False}  # design-doc claim, unverified
MAX_PAUSE_MS = float(os.environ.get("VLLM_TETNIC_LAYA_MAX_PAUSE_MS", "250"))  # absolute cap
# Daniel 2026-11-02: the pause budget is the duration of ONE Laya inference, nothing more. The ceiling of a round is
# the runner's estimated run time x PAUSE_FACTOR (at least PAUSE_FLOOR_MS for timing noise), never above MAX_PAUSE_MS.
PAUSE_FACTOR = float(os.environ.get("VLLM_TETNIC_LAYA_PAUSE_FACTOR", "1.5"))
PAUSE_FLOOR_MS = float(os.environ.get("VLLM_TETNIC_LAYA_PAUSE_FLOOR_MS", "10"))
# Reserve mode: set aside a round's memory ONCE (at warm-up; on Flash-Next taken from the expert cache for good), so a
# round does no memory work at all: pause = the inference, paused requests untouched. 0 = borrow per round.
# "auto" (default, Claude's call 2026-11-02 with Daniel's go-ahead): reserve the runner's own vram_bytes the first time a
# runner is warmed up or called; nothing is reserved while no runner is configured. A number = that many MiB; 0 = borrow
# per round (on a card with no spare memory most rounds are then refused as too_slow by the one-inference budget).
_RESERVE = os.environ.get("VLLM_TETNIC_LAYA_RESERVE_MIB", "auto").strip()
RESERVE_MIB = -1 if _RESERVE == "auto" else int(_RESERVE)
VRAM_MIB = int(os.environ.get("VLLM_TETNIC_LAYA_VRAM_MIB", "1536"))
H2D_GBPS = float(os.environ.get("VLLM_TETNIC_LAYA_H2D_GBPS", "10"))
# tetnic 2026-11-09: a state the runner would cut to fit its max_len is refused before the pause ("truncated"):
# an answer about part of the state answers a different question. 1 = allow and report truncated: true.
ALLOW_TRUNCATED = os.environ.get("VLLM_TETNIC_LAYA_ALLOW_TRUNCATED", "0") == "1"
PROBE_MAX_MIB = 4096
# where Laya's weights live on this machine (handed to a runner that accepts weights_dir); see LAYA.md
WEIGHTS_DIR = os.path.expanduser(os.environ.get("VLLM_TETNIC_LAYA_WEIGHTS", "~/models/laya"))


class _Dev:
    """What a round needs from the device, on every tetnic backend: CUDA / ROCm (torch.cuda) and the rest (Vulkan
    plugin, CPU), whose torch device is the CPU and whose buffers live in system RAM (amd5900 iGPU)."""

    def __init__(self):
        from vllm.platforms import current_platform  # noqa: PLC0415
        self.p = current_platform
        self.cuda = bool(getattr(current_platform, "is_cuda_alike", lambda: False)()) and torch.cuda.is_available()
        # the platform class says what really runs (the Vulkan plugin reports device_type "cpu")
        self.name = f"{type(current_platform).__name__}/{'cuda' if self.cuda else 'host-memory'}"

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()
        else:
            try:
                self.p.synchronize()
            except Exception:  # noqa: BLE001
                pass

    def slack(self) -> int:
        """Bytes this process can allocate without lending anything."""
        if self.cuda:
            return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        import psutil  # noqa: PLC0415
        return int(psutil.virtual_memory().available)

    def allocated(self) -> int:
        if self.cuda:
            return torch.cuda.memory_allocated()
        import psutil  # noqa: PLC0415
        return int(psutil.Process().memory_info().rss)

    def release_cached(self):
        if self.cuda:
            torch.cuda.empty_cache()

    def torch_device(self, fallback):
        return fallback if self.cuda else torch.device("cpu")


_dev: _Dev | None = None


def dev() -> _Dev:
    global _dev
    if _dev is None:
        _dev = _Dev()
    return _dev

_runner = None
_runner_loaded = False
_lock = threading.Lock()
_reserve: torch.Tensor | None = None  # reserve mode: the round's memory, held between rounds
_reserve_info: dict = {}


class LayaError(Exception):
    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code, self.extra = code, extra


class ProbeRunner:
    """Exercises a round end to end - borrows the VRAM, writes all of it, runs GEMMs for est_ms - to measure the
    pause and the restore. Not a classifier: it returns no choice and real stays False."""

    real = False

    def __init__(self):
        self.vram_bytes = VRAM_MIB << 20
        self.est_ms = 20.0

    def warm(self, device):
        """One-time start-up (the GEMM library's handle and kernels) at warm-up, not inside the first round."""
        a = torch.randn(1024, 1024, device=device, dtype=torch.float16)
        if a.device.type == "cpu":
            a = a.float()
        torch.tanh(a @ a)
        dev().sync()

    def decide(self, context_state, choices, choice_criteria, device, vram_bytes=None, est_ms=None, workspace=None):
        n = int(vram_bytes or self.vram_bytes)
        t = float(est_ms if est_ms is not None else self.est_ms)
        buf = workspace[:n] if workspace is not None else torch.empty(n, dtype=torch.uint8, device=device)
        buf.fill_(1)  # touch every byte: the borrowed (or reserved) space really holds it
        a = torch.randn(1024, 1024, device=device, dtype=torch.float16)
        t0 = time.perf_counter()
        iters = 0
        if a.device.type == "cpu":
            a = a.float()  # CPU matmul in fp16 is slow / unsupported on some builds
        while (time.perf_counter() - t0) * 1000 < t:
            a = torch.tanh(a @ a)
            dev().sync()
            iters += 1
        del buf
        return {"probe": True, "bytes_touched": n, "gemm_iters": iters}


def _get_runner():
    global _runner, _runner_loaded
    if not _runner_loaded:
        spec = os.environ.get("VLLM_TETNIC_LAYA_RUNNER", "").strip()
        if spec == "probe":
            _runner = ProbeRunner()
        elif spec:
            mod, _, cls = spec.partition(":")
            klass = getattr(importlib.import_module(mod), cls)
            import inspect  # noqa: PLC0415
            takes = "weights_dir" in inspect.signature(klass).parameters  # a runner that takes its weights location
            _runner = klass(weights_dir=WEIGHTS_DIR) if takes else klass()
        _runner_loaded = True
    return _runner


def capabilities() -> dict:
    """LayaCapabilities as data: model is True only when a runner with real weights is configured."""
    r = _get_runner()
    out = {"min_choices": MIN_CHOICES, "max_choices": MAX_CHOICES, "context_window_tokens": dict(CONTEXT_WINDOW),
           "model": bool(r is not None and getattr(r, "real", False)), "runner": type(r).__name__ if r else None,
           "max_pause_ms": MAX_PAUSE_MS, "pause_factor": PAUSE_FACTOR, "allow_truncated": ALLOW_TRUNCATED}
    if r is not None and hasattr(r, "describe"):
        info = r.describe()
        out.update(info)
        # the runner's real sequence budget per checkpoint replaces the design doc's unverified 192/256
        out["context_window_tokens"] = {"max_len": info.get("max_len"), "verified": True,
                                        "note": "state room = max_len - the question's head; laya_decide reports it"}
    return out


def _validate(req: dict) -> tuple[str, list[str], str | None]:
    ckpt = req.get("checkpoint")
    if ckpt is not None and not isinstance(ckpt, str):
        raise LayaError("bad_request", "checkpoint must be a string when given")
    cs = req.get("context_state")
    choices = req.get("choices")
    crit = req.get("choice_criteria")
    if not isinstance(cs, str):
        raise LayaError("bad_request", "context_state must be a string")
    if not isinstance(choices, list) or not all(isinstance(c, str) for c in choices):
        raise LayaError("bad_request", "choices must be a list of strings")
    if not MIN_CHOICES <= len(choices) <= MAX_CHOICES:
        raise LayaError("bad_request", f"choices: {len(choices)} given, {MIN_CHOICES}..{MAX_CHOICES} allowed "
                                       "(rejected, not truncated)")
    if crit is not None and not isinstance(crit, str):
        raise LayaError("bad_request", "choice_criteria must be a string when given")
    return cs, choices, crit


_warmed = False


def _warm(runner, device):
    """The runner's optional warm(device): one-time start-up kept out of the first round's pause."""
    global _warmed
    if not _warmed and hasattr(runner, "warm"):
        runner.warm(dev().torch_device(device))
    _warmed = True


def reserve(model, device) -> dict:
    """Reserve mode (RESERVE_MIB > 0): set aside the round's memory once - from free memory, else lent from the model
    for good (no restore). Idempotent; called at warm-up (capabilities) and before the first round."""
    global _reserve, _reserve_info
    if RESERVE_MIB == 0 or _reserve is not None:
        return _reserve_info
    runner = _get_runner()
    if runner is None:
        return _reserve_info
    d = dev()
    need = (RESERVE_MIB << 20) if RESERVE_MIB > 0 else int(runner.vram_bytes)
    t0 = time.perf_counter()
    short = need + (64 << 20) - d.slack()
    lent = 0
    if short > 0:
        lend = getattr(model, "tetnic_space_lend", None)
        lendable = getattr(model, "tetnic_space_lendable", lambda: 0)()
        if lend is None or short > lendable:
            _reserve_info = {"reserved_mib": 0, "reserve_error": f"need {need >> 20} MiB, {d.slack() >> 20} free, "
                                                                f"{lendable >> 20} lendable"}
            return _reserve_info
        lent, _ = lend(short)  # kept for good: the expert cache is smaller by this much while the reserve holds
    _reserve = torch.empty(need, dtype=torch.uint8, device=d.torch_device(device))
    d.sync()
    _reserve_info = {"reserved_mib": need >> 20, "reserve_lent_mib": lent >> 20,
                     "reserve_ms": round((time.perf_counter() - t0) * 1000, 1)}
    return _reserve_info


def run_round(model, req: dict, device) -> dict:
    """One Laya round on this worker (see the module docstring). Raises LayaError for refusals."""
    if not _lock.acquire(blocking=False):
        raise LayaError("busy", "a Laya round is already running")
    try:
        return _round(model, req, device)
    finally:
        _lock.release()


def _round(model, req: dict, device) -> dict:
    cs, choices, crit = _validate(req)
    runner = _get_runner()  # one-time setup (runner, device platform) stays outside the pause clock
    d = dev()
    if runner is not None:
        reserve(model, device)  # reserve mode: once, before the first round's clock
        _warm(runner, device)
    t_start = time.perf_counter()
    if runner is None:
        raise LayaError("model_absent", "no Laya runner configured (VLLM_TETNIC_LAYA_RUNNER); model: false",
                        model=False)
    probe = isinstance(runner, ProbeRunner)
    need = int(runner.vram_bytes)
    est_ms = float(getattr(runner, "est_ms", 0.0))
    ckpt = req.get("checkpoint")
    measured = None
    if not probe and hasattr(runner, "measure"):
        # per request (tokenizing the state costs ms): which checkpoint, will the state fit, how long will it run
        try:
            measured = runner.measure(cs, choices, crit, ckpt)
        except ValueError as e:  # an unknown / not loaded checkpoint
            raise LayaError("bad_request", str(e)) from None
        est_ms = float(measured["est_ms"])
        if measured.get("options_distinct", len(choices)) < len(choices):
            # Two options cut to the same tokens cannot be told apart by the model: the answer would pick between
            # candidates the caller did not offer as distinct (laya #538). Refused before the pause, never guessed.
            raise LayaError("bad_request", f"{len(choices) - measured['options_distinct']} option(s) are "
                                           "indistinguishable after the head budget; shorten or reword the choices",
                            **measured)
        if not measured["fits"] and not ALLOW_TRUNCATED:
            raise LayaError("truncated", f"state is {measured['state_tokens']} tokens; checkpoint "
                                         f"{measured['checkpoint']} reads {measured['state_room']} with this question "
                                         "(rejected, not truncated)", **measured)
    elif ckpt is not None and not probe:
        raise LayaError("bad_request", f"runner {type(runner).__name__} has one checkpoint; 'checkpoint' not supported")
    if probe:  # the probe may be told how much to borrow and how long to run, to map the round's cost
        if req.get("probe_vram_mib") is not None:
            need = min(int(req["probe_vram_mib"]), PROBE_MAX_MIB) << 20
        if req.get("probe_ms") is not None:
            est_ms = float(req["probe_ms"])
    margin = 64 << 20

    device = d.torch_device(device)
    d.sync()
    alloc0 = d.allocated()
    slack = d.slack()
    use_reserve = _reserve is not None and need <= _reserve.numel()
    short = 0 if use_reserve else need + margin - slack
    lend = getattr(model, "tetnic_space_lend", None)
    lendable = getattr(model, "tetnic_space_lendable", lambda: 0)()
    if short > 0 and (lend is None or short > lendable):
        raise LayaError("no_vram", f"need {need >> 20} MiB: {slack >> 20} MiB free in this process, "
                                   f"{lendable >> 20} MiB lendable; the ladder stops here (no KV eviction, no "
                                   "weight offload)", need_mib=need >> 20, slack_mib=slack >> 20,
                        lendable_mib=lendable >> 20)
    # the pause estimate, before anything is lent: the restore copies back what was lent
    lend_est = max(0, short)
    est_pause = est_ms + lend_est / (H2D_GBPS * 1e9) * 1000 + (time.perf_counter() - t_start) * 1000
    # one inference, nothing more: the runner's estimate x PAUSE_FACTOR, within [PAUSE_FLOOR_MS, MAX_PAUSE_MS]
    ceiling = min(MAX_PAUSE_MS, max(PAUSE_FLOOR_MS, est_ms * PAUSE_FACTOR))
    if req.get("max_pause_ms"):
        ceiling = min(ceiling, float(req["max_pause_ms"]))  # a caller may ask for less, never for more
    if est_pause > ceiling:
        raise LayaError("too_slow", f"estimated pause {est_pause:.0f} ms (run {est_ms:.0f} + restore "
                                    f"{lend_est >> 20} MiB at {H2D_GBPS:g} GB/s) > ceiling {ceiling:.0f} ms",
                        est_pause_ms=round(est_pause, 1), max_pause_ms=ceiling)

    snap, lent = None, 0
    t0 = time.perf_counter()
    if short > 0:
        lent, snap = lend(short)
    d.sync()
    t1 = time.perf_counter()
    try:
        ws = _reserve if use_reserve else None
        if probe:
            result = runner.decide(cs, choices, crit, device, vram_bytes=need, est_ms=est_ms, workspace=ws)
        else:
            kw = {"workspace": ws} if ws is not None else {}
            if measured is not None:
                kw["checkpoint"] = measured["checkpoint"]
            result = runner.decide(cs, choices, crit, device, **kw)
        # Validate OUTSIDE the branches. This check used to live in the non-reserve branch only, so in reserve
        # mode -- the mode deployed on amd5900 -- a runner returning an out-of-range index was passed straight
        # through and used to index choices[] a few lines below, turning a broken runner into an IndexError
        # raised inside the paused round rather than an honest refusal. A malformed answer must be a refusal
        # with a code, like every other failure mode here.
        if not probe:
            idx = result.get("index") if isinstance(result, dict) else None
            if not isinstance(idx, int) or not 0 <= idx < len(choices):
                raise LayaError("internal", f"runner returned no valid index: {result!r}")
        d.sync()
    finally:
        t2 = time.perf_counter()
        if not use_reserve:
            d.release_cached()  # the round's blocks back to the device, so the lent segments can be reallocated
        restored = {"restored_exact": True}
        if snap is not None:
            restored = model.tetnic_space_restore(snap)
        d.sync()
        t3 = time.perf_counter()
    pause = (t3 - t_start) * 1000
    out = {
        "model": bool(getattr(runner, "real", False)),
        "result": None if probe else {
            "index": result["index"],
            "choice": choices[result["index"]],
            "scores": result.get("scores"),
            # Pass the trust signals through rather than dropping them. `confidence` is the field Laya's own
            # card says to gate on (AUROC 0.77, vs act_probability at 0.30 -- worse than random), and with it
            # absent callers were left gating on scores[index], which is a DIFFERENT quantity: on a measured
            # 3-choice answer those were 0.5559 and 0.0978. Gating on the wrong one means acting on far more
            # low-margin decisions than intended, silently. checkpoint and truncated ride along because a
            # truncated state or an unexpected checkpoint changes how much the answer is worth.
            **{k: result[k] for k in ("answer_confidence", "confidence", "gate_on", "temperature",
                                      "temperature_value", "checkpoint", "truncated",
                                      "elapsed_ms", "state_tokens_dropped") if k in result},
        },
        "probe": result if probe else None,
        "estimate": measured,
        "runner": type(runner).__name__,
        "pause_ms": round(pause, 2),
        "phases_ms": {"plan": round((t0 - t_start) * 1000, 2), "make_space": round((t1 - t0) * 1000, 2),
                      "run": round((t2 - t1) * 1000, 2), "restore": round((t3 - t2) * 1000, 2)},
        "borrowed_mib": need >> 20, "slack_mib": slack >> 20, "lent_mib": lent >> 20,
        "allocated_delta_mib": round((d.allocated() - alloc0) / 2**20, 2), "backend": d.name,
        "over_ceiling": pause > ceiling, "max_pause_ms": round(ceiling, 1), "reserved": use_reserve,
    }
    out.update(restored)
    return out


def lend_count(nbytes: int, seg_bytes: int) -> int:
    return max(1, math.ceil(nbytes / max(1, seg_bytes)))


def _worker_model(worker):
    for get in (lambda w: w.get_model(), lambda w: w.model_runner.get_model(), lambda w: w.model_runner.model):
        try:
            m = get(worker)
            if m is not None:
                return m
        except Exception:  # noqa: BLE001
            continue
    return None


def worker_round(worker, req: dict) -> dict:
    """collective_rpc target (a plain function, so it runs on any worker class: CUDA, the Vulkan plugin's, CPU).
    TP rank 0 runs the round; other ranks return at once (the round has no collectives)."""
    if int(getattr(worker, "rank", 0) or 0) != 0:
        return {"skipped_rank": int(worker.rank)}
    try:
        return {"ok": True, **run_round(_worker_model(worker), req, getattr(worker, "device", None))}
    except LayaError as e:
        return {"ok": False, "code": e.code, "message": str(e), **e.extra}
    except Exception as e:  # noqa: BLE001
        # A worker failure must still be an ANSWER, never a silence. Anything escaping here leaves the IPC
        # client waiting for a reply that never arrives, and on a tetnic a client waiting on a paused engine
        # is a stalled consensus member. Observed on the Vulkan/host-memory path: laya_decide blocked for
        # the full client timeout on every case while laya_capabilities answered in ms through the same
        # collective_rpc -- so the RPC works and something inside run_round raised non-LayaError.
        return {"ok": False, "code": "round_failed",
                "message": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc(limit=8)}


def worker_capabilities(worker) -> dict:
    if int(getattr(worker, "rank", 0) or 0) != 0:
        return {"skipped_rank": int(worker.rank)}
    out = capabilities()  # also warms the runner and the device layer for the first round
    r = _get_runner()
    if r is not None:
        out.update(reserve(_worker_model(worker), getattr(worker, "device", None)))
        _warm(r, getattr(worker, "device", None))
    out["backend"] = dev().name
    return out

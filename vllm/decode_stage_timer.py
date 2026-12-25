# SPDX-License-Identifier: Apache-2.0
# Dump camera: comparable decode-stage GPU times for 1Cat vs graft.
# Kill: VLLM_DECODE_STAGE_TIMER=0 (default off).
# JSONL: VLLM_DECODE_STAGE_TIMER_PATH (default ~/logs/vllm-main-1cat/decode-stages.jsonl)

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

_TLS = threading.local()


def enabled() -> bool:
    return os.environ.get("VLLM_DECODE_STAGE_TIMER", "0").strip() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _skip_capture() -> bool:
    try:
        if torch.compiler.is_compiling():
            return True
    except Exception:
        pass
    if not torch.cuda.is_available():
        return True
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return 0


def _path() -> Path:
    raw = os.environ.get("VLLM_DECODE_STAGE_TIMER_PATH")
    if raw:
        return Path(raw).expanduser()
    return Path.home() / "logs" / "vllm-main-1cat" / "decode-stages.jsonl"


def _pack() -> str:
    return os.environ.get("VLLM_DECODE_STAGE_TIMER_PACK", "unknown")


def _skip_steps() -> int:
    try:
        return max(0, int(os.environ.get("VLLM_DECODE_STAGE_TIMER_SKIP", "2")))
    except ValueError:
        return 2


def _max_steps() -> int:
    try:
        return max(1, int(os.environ.get("VLLM_DECODE_STAGE_TIMER_STEPS", "16")))
    except ValueError:
        return 16


def begin_step(**extra: object) -> None:
    if not enabled() or _skip_capture():
        return
    st = getattr(_TLS, "step", 0)
    _TLS.step = st + 1
    _TLS.extra = extra
    _TLS.pending = []
    _TLS.cpu = {}
    _TLS.t0 = time.perf_counter()


def _recording() -> bool:
    if not enabled() or _skip_capture():
        return False
    st = getattr(_TLS, "step", 0)
    if st <= _skip_steps():
        return False
    if st - _skip_steps() > _max_steps():
        return False
    return True


def timed(label: str):
    def deco(fn):
        def wrapped(*args, **kwargs):
            with decode_stage(label):
                return fn(*args, **kwargs)

        return wrapped

    return deco


@contextmanager
def decode_stage(label: str) -> Iterator[None]:
    if not _recording():
        yield
        return
    pending = getattr(_TLS, "pending", None)
    cpu = getattr(_TLS, "cpu", None)
    if pending is None or cpu is None:
        yield
        return
    cpu0 = time.perf_counter()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        end.record()
        pending.append((label, start, end))
        cpu[label] = cpu.get(label, 0.0) + (time.perf_counter() - cpu0) * 1000.0


def end_step() -> None:
    if not enabled():
        return
    pending = getattr(_TLS, "pending", None)
    if not pending and not getattr(_TLS, "cpu", None):
        return
    st = getattr(_TLS, "step", 0)
    if st <= _skip_steps() or st - _skip_steps() > _max_steps():
        _TLS.pending = []
        _TLS.cpu = {}
        return
    if _rank() != 0:
        _TLS.pending = []
        _TLS.cpu = {}
        return
    gpu: dict[str, float] = defaultdict(float)
    if pending:
        torch.cuda.synchronize()
        for label, start, end in pending:
            try:
                gpu[label] += float(start.elapsed_time(end))
            except Exception:
                pass
    wall_ms = (time.perf_counter() - getattr(_TLS, "t0", time.perf_counter())) * 1000.0
    rec = {
        "pack": _pack(),
        "step": st,
        "rank": _rank(),
        "pid": os.getpid(),
        "wall_ms": round(wall_ms, 3),
        "gpu_ms": {k: round(v, 3) for k, v in sorted(gpu.items())},
        "cpu_ms": {
            k: round(v, 3) for k, v in sorted(getattr(_TLS, "cpu", {}).items())
        },
        "extra": getattr(_TLS, "extra", {}) or {},
    }
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    _TLS.pending = []
    _TLS.cpu = {}

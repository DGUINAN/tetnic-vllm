# SPDX-License-Identifier: Apache-2.0
"""Adaptive prefill chunk size (tetnic, 2026-10-02).

Design: progress-reports/2026-10-02-adaptive-chunk-design.md.

Each scheduler step picks the prefill cap: large chunks when no other request
is decoding (a lone long prompt finishes sooner), small ones when others are
decoding (their streams pause for one step per chunk). The launch-time
ceiling (long_prefill_token_threshold / max_num_batched_tokens) sizes memory
at startup and is never exceeded. The policy settings are live: the
scheduler reads them every step, and `update()` changes them while serving.
"""

import os
import threading
import time
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class AdaptiveChunkSettings:
    enabled: bool = False
    alone: int = 0          # 0 = the launch ceiling
    busy: int = 1648        # one 1,648-token page in align mode
    busy_min: int = 1       # decoding requests that make the box "busy"
    stall_s: float = 0.0    # > 0: pick the busy chunk from a pause target
    # decode_steps > 0 (tetnic 2026-11-20, ai-1 crawl): while requests decode, prefill runs on one step in
    # decode_steps + 1; the others are pure decode (fast CUDA-graph steps). EngineCore applies it through
    # upstream's prefill_schedule_interval defer path. 0 = every step may prefill (old behavior).
    decode_steps: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_env(cls) -> "AdaptiveChunkSettings":
        return cls(
            enabled=os.environ.get("VLLM_ADAPTIVE_CHUNK", "0") == "1",
            alone=_env_int("VLLM_ADAPTIVE_CHUNK_ALONE", 0),
            busy=_env_int("VLLM_ADAPTIVE_CHUNK_BUSY", 1648),
            busy_min=_env_int("VLLM_ADAPTIVE_CHUNK_BUSY_MIN", 1),
            stall_s=_env_float("VLLM_ADAPTIVE_CHUNK_STALL_S", 0.0),
            decode_steps=_env_int("VLLM_ADAPTIVE_CHUNK_DECODE_STEPS", 0),
        )

    def update(self, **values) -> dict:
        """Change settings while serving; returns the new values."""
        with self._lock:
            for key, value in values.items():
                if key.startswith("_") or not hasattr(self, key):
                    raise KeyError(f"unknown adaptive-chunk setting {key!r}")
                kind = type(getattr(self, key))
                if kind is bool:
                    value = str(value).lower() in ("1", "true", "yes", "on")
                setattr(self, key, kind(value))
            return self.snapshot()

    def snapshot(self) -> dict:
        return {
            "enabled": self.enabled,
            "alone": self.alone,
            "busy": self.busy,
            "busy_min": self.busy_min,
            "stall_s": self.stall_s,
            "decode_steps": self.decode_steps,
        }


class PrefillRate:
    """EMA of wall seconds per prefill token, from consecutive schedule()
    calls (the step between two calls ran the previous step's tokens)."""

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.sec_per_token: float | None = None
        self._last_t: float | None = None
        self._last_prefill_tokens = 0

    def on_schedule(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self._last_t is not None and self._last_prefill_tokens > 0:
            sample = (now - self._last_t) / self._last_prefill_tokens
            self.sec_per_token = (
                sample if self.sec_per_token is None
                else self.alpha * sample + (1 - self.alpha) * self.sec_per_token
            )
        self._last_t = now

    def scheduled(self, prefill_tokens: int) -> None:
        self._last_prefill_tokens = prefill_tokens


def prefill_cap(
    settings: AdaptiveChunkSettings,
    ceiling: int,
    num_decoding: int,
    sec_per_token: float | None,
) -> int:
    """Prefill token cap for this step. ceiling <= 0 means no long-prefill
    cap was configured; the policy then only applies when enabled with an
    explicit alone/busy size."""
    if not settings.enabled:
        return ceiling

    def bound(n: int) -> int:
        n = max(1, int(n))
        return min(n, ceiling) if ceiling > 0 else n

    if num_decoding < settings.busy_min:
        return bound(settings.alone) if settings.alone > 0 else ceiling
    if settings.stall_s > 0 and sec_per_token:
        target = int(settings.stall_s / sec_per_token)
        return bound(max(settings.busy, target))
    return bound(settings.busy)

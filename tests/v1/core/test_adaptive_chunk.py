# SPDX-License-Identifier: Apache-2.0
"""Adaptive prefill chunk policy (tetnic 2026-10-02,
progress-reports/2026-10-02-adaptive-chunk-design.md)."""

import pytest

from vllm.v1.core.sched.adaptive_chunk import (
    AdaptiveChunkSettings,
    PrefillRate,
    prefill_cap,
)

CEIL = 8192


def test_disabled_is_todays_threshold():
    s = AdaptiveChunkSettings(enabled=False, alone=4096, busy=1648)
    for decoding in (0, 1, 8):
        assert prefill_cap(s, CEIL, decoding, 1e-3) == CEIL
    assert prefill_cap(s, 0, 3, None) == 0


def test_alone_uses_ceiling_or_alone_size():
    assert prefill_cap(AdaptiveChunkSettings(enabled=True), CEIL, 0, None) == CEIL
    s = AdaptiveChunkSettings(enabled=True, alone=4096)
    assert prefill_cap(s, CEIL, 0, None) == 4096
    s = AdaptiveChunkSettings(enabled=True, alone=20000)
    assert prefill_cap(s, CEIL, 0, None) == CEIL  # never above the launch ceiling


def test_busy_uses_busy_size_and_threshold():
    s = AdaptiveChunkSettings(enabled=True, busy=1648, busy_min=2)
    assert prefill_cap(s, CEIL, 1, None) == CEIL  # 1 decoding < busy_min
    assert prefill_cap(s, CEIL, 2, None) == 1648
    assert prefill_cap(s, CEIL, 8, None) == 1648


def test_stall_target_picks_chunk_from_rate():
    s = AdaptiveChunkSettings(enabled=True, busy=1648, stall_s=3.0)
    # 1 ms per prefill token -> 3000 tokens fit a 3 s pause
    assert prefill_cap(s, CEIL, 1, 1e-3) == 3000
    # very slow steps: never below the busy floor
    assert prefill_cap(s, CEIL, 1, 1.0) == 1648
    # very fast steps: never above the ceiling
    assert prefill_cap(s, CEIL, 1, 1e-6) == CEIL
    # no rate yet: busy size
    assert prefill_cap(s, CEIL, 1, None) == 1648


def test_live_update_and_validation():
    s = AdaptiveChunkSettings()
    snap = s.update(enabled="1", busy="3296", stall_s="2.5")
    assert snap == {"enabled": True, "alone": 0, "busy": 3296, "busy_min": 1,
                    "stall_s": 2.5, "decode_steps": 0}
    assert s.update(decode_steps="2")["decode_steps"] == 2
    assert s.update(enabled="0")["enabled"] is False
    with pytest.raises(KeyError):
        s.update(nonsense=1)
    with pytest.raises(KeyError):
        s.update(_lock=None)


def test_from_env(monkeypatch):
    monkeypatch.setenv("VLLM_ADAPTIVE_CHUNK", "1")
    monkeypatch.setenv("VLLM_ADAPTIVE_CHUNK_BUSY", "3296")
    monkeypatch.setenv("VLLM_ADAPTIVE_CHUNK_STALL_S", "4")
    s = AdaptiveChunkSettings.from_env()
    assert s.enabled and s.busy == 3296 and s.stall_s == 4.0 and s.busy_min == 1


def test_prefill_rate_ema():
    r = PrefillRate(alpha=0.5)
    r.on_schedule(now=0.0)
    r.scheduled(1000)
    r.on_schedule(now=1.0)          # 1 s for 1000 tokens
    assert r.sec_per_token == pytest.approx(1e-3)
    r.scheduled(1000)
    r.on_schedule(now=4.0)          # 3 s for 1000 tokens -> EMA 2e-3
    assert r.sec_per_token == pytest.approx(2e-3)
    r.scheduled(0)                  # decode-only step: no sample
    r.on_schedule(now=100.0)
    assert r.sec_per_token == pytest.approx(2e-3)


def test_scheduler_per_step_cap_and_stats():
    """The scheduler's per-step cap follows the policy and is visible in the
    stats served by /tetnic/scheduler."""
    from types import SimpleNamespace

    from .utils import create_scheduler

    sched = create_scheduler(long_prefill_token_threshold=4096)
    decoding = SimpleNamespace(num_computed_tokens=10, num_prompt_tokens=5)
    prefilling = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=5)
    prefilling2 = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=5)
    # Policy off: the threshold, except for a lone request, which has
    # nobody to starve and gets no cap (vLLM #57951).
    assert sched._compute_prefill_cap() == 0
    sched.running = [prefilling, prefilling2]
    assert sched._compute_prefill_cap() == 4096
    sched.adaptive_chunk.update(enabled=True, busy=1648, busy_min=1)
    sched.running = [prefilling]
    assert sched._compute_prefill_cap() == 0  # alone: no cap
    sched.running = [prefilling, prefilling2]
    assert sched._compute_prefill_cap() == 4096  # nobody decoding: ceiling
    sched.running = [prefilling, decoding]
    assert sched._compute_prefill_cap() == 1648
    sched.running = []
    stats = sched.adaptive_chunk_stats()
    assert stats["ceiling"] == 4096
    assert stats["steps_per_cap"] == {0: 1, 4096: 1, 1648: 1}


def test_decode_steps_from_env(monkeypatch):
    monkeypatch.setenv("VLLM_ADAPTIVE_CHUNK_DECODE_STEPS", "3")
    assert AdaptiveChunkSettings.from_env().decode_steps == 3
    monkeypatch.delenv("VLLM_ADAPTIVE_CHUNK_DECODE_STEPS")
    assert AdaptiveChunkSettings.from_env().decode_steps == 0

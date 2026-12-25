# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host tier startup knobs (progress-reports/HOST-TIER.md): defaults, bad
values fail the boot, and each knob reaches the code it controls."""

import pytest

from tests.v1.simple_kv_offload.test_host_draft_transfer import _config
from vllm.utils import torch_utils
from vllm.v1.simple_kv_offload import host_settings
from vllm.v1.simple_kv_offload.host_settings import host_tier_settings, resolve_pin
from vllm.v1.simple_kv_offload.tier_pools import host_blocks_per_backing, transfer_backings

KNOBS = (
    "VLLM_KV_HOST_PIN",
    "VLLM_KV_HOST_DRAFT",
    "VLLM_KV_HOST_DRAFT_FRACTION",
    "VLLM_KV_HOST_STREAM_PRIORITY",
    "VLLM_KV_HOST_MODE",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)


def test_defaults():
    s = host_tier_settings()
    assert (s.pin, s.draft, s.draft_fraction, s.stream_priority, s.mode) == (
        "auto", False, None, "low", "eager",
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("VLLM_KV_HOST_PIN", "yes"),
        ("VLLM_KV_HOST_DRAFT", "true"),
        ("VLLM_KV_HOST_DRAFT_FRACTION", "1.5"),
        ("VLLM_KV_HOST_DRAFT_FRACTION", "0"),
        ("VLLM_KV_HOST_STREAM_PRIORITY", "high"),
        ("VLLM_KV_HOST_MODE", "writeback"),
    ],
)
def test_bad_values_fail(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        host_tier_settings()


def test_pin_resolution(monkeypatch):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", True)
    for value, want in (("auto", True), ("on", True), ("off", False)):
        monkeypatch.setenv("VLLM_KV_HOST_PIN", value)
        assert resolve_pin(host_tier_settings()) is want
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setenv("VLLM_KV_HOST_PIN", "auto")
    assert resolve_pin(host_tier_settings()) is False
    monkeypatch.setenv("VLLM_KV_HOST_PIN", "on")
    with pytest.raises(RuntimeError, match="VLLM_KV_HOST_PIN=on"):
        resolve_pin(host_tier_settings())


def test_draft_fraction_sets_host_split(monkeypatch):
    _, cfg = _config(monkeypatch, draft=True)
    backings = transfer_backings(cfg)
    size = {b: next(t for t in cfg.kv_cache_tensors if t.backing_id == b).size
            for b in backings}
    primary = max(backings, key=size.get)
    other = next(b for b in backings if b != primary)
    per_block = {b: size[b] // cfg.num_blocks_of(
        next(t for t in cfg.kv_cache_tensors if t.backing_id == b)) for b in backings}
    cap = 10**9
    for f in (0.05, 0.25):
        blocks = host_blocks_per_backing(cfg, cap, backings, f)
        got = blocks[other] * per_block[other] / cap
        assert abs(got - f) < 0.01
        assert blocks[primary] * per_block[primary] <= cap * (1 - f) + per_block[primary]
    # auto keeps the GPU ratio (what the worker and scheduler did before)
    auto = host_blocks_per_backing(cfg, cap, backings, None)
    assert host_blocks_per_backing(cfg, cap, backings) == auto


def test_settings_log_names_every_knob(monkeypatch, caplog):
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", True)
    lines = []
    monkeypatch.setattr(host_settings.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    host_settings.log_host_tier_settings("scheduler")
    assert lines and all(
        k in lines[0] for k in ("pin=auto (resolved pinned)", "draft=0", "draft_fraction=auto",
                                "stream_priority=low", "mode=eager")
    )

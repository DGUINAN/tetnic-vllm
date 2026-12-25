# SPDX-License-Identifier: Apache-2.0
"""VLLM_KV_SWA_SHARED_CHUNK: the window-bounded (draft) pool reserves every
seat's window plus shared in-flight steps instead of window + a full prefill
chunk per seat (tetnic, 2026-09-28)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_cache_planning as ku
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    sliding_window_layer,
)

# DFlash2 draft on the reference box: window 2048, block 1648, async (2 batches).
# 12-09 merge: the window is a SlidingWindowManager param, groups are KVCacheGroup.
LAYER = sliding_window_layer(
    sliding_window=2048,
    block_size=1648,
    num_kv_heads=2,
    head_size=256,
    dtype=torch.float16,
)
GROUP = make_kv_cache_group(["draft.0"], LAYER)


def _admission_blocks(in_flight_tokens: int) -> int:
    return GROUP.manager_cls.max_admission_blocks(
        GROUP.manager_config, GROUP.block_size, in_flight_tokens, 262144
    )


def _config(chunk, seats=8, batched=8192, batches=2, spec_tokens=7):
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=batched,
            long_prefill_token_threshold=chunk,
            max_num_seqs=seats,
        ),
        max_concurrent_batches=batches,
        num_speculative_tokens=spec_tokens,
        model_config=SimpleNamespace(max_model_len=262144),
    )
    cfg.max_in_flight_tokens = batches * batched
    return cfg


@pytest.mark.parametrize("knob", ["0", "1"])
def test_2k_chunks_unchanged(monkeypatch, knob):
    monkeypatch.setenv("VLLM_KV_SWA_SHARED_CHUNK", knob)
    assert ku._group_seat_pages(_config(2048), GROUP) == 5


def test_8k_chunks(monkeypatch):
    monkeypatch.setenv("VLLM_KV_SWA_SHARED_CHUNK", "0")
    assert ku._group_seat_pages(_config(8192), GROUP) == 13  # 104 blocks
    monkeypatch.setenv("VLLM_KV_SWA_SHARED_CHUNK", "1")
    assert ku._group_seat_pages(_config(8192), GROUP) == 7  # 56 blocks


@pytest.mark.parametrize("seats", [1, 2, 8, 64])
@pytest.mark.parametrize("chunk", [512, 2048, 8192])
@pytest.mark.parametrize("batches", [1, 2])
def test_invariants(monkeypatch, seats, chunk, batches):
    """Never above the per-seat bound; the pool always holds one request at
    its runtime admission cap (#39734); and it covers every seat's window
    plus two whole steps of the batch."""
    cfg = _config(chunk, seats=seats, batches=batches)
    monkeypatch.setenv("VLLM_KV_SWA_SHARED_CHUNK", "0")
    per_seat = ku._group_seat_pages(cfg, GROUP)
    monkeypatch.setenv("VLLM_KV_SWA_SHARED_CHUNK", "1")
    shared = ku._group_seat_pages(cfg, GROUP)
    assert shared <= per_seat
    cap = _admission_blocks(cfg.max_in_flight_tokens)
    assert seats * shared >= min(cap, seats * per_seat)
    if shared < per_seat:
        window = _admission_blocks(batches * 8)
        step = min(8192, seats * chunk)
        assert seats * shared >= seats * window + cdiv(2 * batches * step, 1648)

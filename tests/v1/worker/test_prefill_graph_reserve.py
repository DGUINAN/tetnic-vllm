# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Worker._prefill_graph_reserve (profile-driven graph-pool
reserve, estimator-off path) and its entry gate in
Worker.determine_available_memory (VLLM_PREFILL_GRAPH_RESERVE, default off).

From: 1Cat vllm/v1/worker/gpu_worker.py  #1544 (eb8448193a),
kernel-agnostic piece. The sizing function is pure config logic, so it is
tested unbound against a fake worker with no GPU and no engine; the gate is
tested by driving determine_available_memory unbound with the surrounding
profiling context patched out, also on a CPU-only box.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import vllm.envs as envs
import vllm.v1.worker.gpu_worker as gpu_worker
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu_worker import Worker


def _fake_worker(
    cudagraph_mode: CUDAGraphMode,
    max_num_seqs: int,
    num_speculative_tokens: int | None,
    capture_sizes: list[int],
) -> SimpleNamespace:
    """A stand-in exposing only what _prefill_graph_reserve reads."""
    spec = None
    if num_speculative_tokens is not None:
        spec = SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=cudagraph_mode,
                cudagraph_capture_sizes=capture_sizes,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            speculative_config=spec,
        )
    )


def test_none_mode_reserves_zero() -> None:
    # No graphs are captured at all: nothing to reserve.
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.NONE, 4, 7, [9, 4096]), 3 * 2**30
        )
        == 0
    )


def test_prefill_size_graphs_reserve_measured_peak() -> None:
    # A capture size above the decode width means prefill-size graphs;
    # the reserve is the measured LM peak, verbatim.
    peak = 3 * 2**30
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.FULL_AND_PIECEWISE, 4, 7, [9, 4096]), peak
        )
        == peak
    )


def test_decode_width_only_reserves_zero() -> None:
    # decode_width = max_num_seqs * (1 + num_speculative_tokens) = 4 * 8 = 32;
    # max capture size 9 <= 32, so only decode-width pools are captured.
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.FULL_AND_PIECEWISE, 4, 7, [9]), 3 * 2**30
        )
        == 0
    )


def test_capture_size_above_decode_width_reserves() -> None:
    # decode_width = 4 * 8 = 32; a 4096-wide graph is prefill-size.
    peak = 123456
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.FULL_AND_PIECEWISE, 4, 7, [9, 4096]), peak
        )
        == peak
    )


def test_no_spec_decode_width_is_max_num_seqs() -> None:
    # Without speculation, decode_width = max_num_seqs = 4; a 9-wide FULL
    # graph is prefill-size.
    peak = 123456
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.FULL, 4, None, [9]), peak
        )
        == peak
    )


def test_negative_peak_clamps_to_zero() -> None:
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.FULL_AND_PIECEWISE, 4, 7, [9, 4096]), -5
        )
        == 0
    )


def test_empty_capture_sizes_reserves_zero() -> None:
    # No capture sizes configured: no prefill-size graphs.
    assert (
        Worker._prefill_graph_reserve(
            _fake_worker(CUDAGraphMode.FULL, 4, None, []), 2**30
        )
        == 0
    )


TOTAL_MEM = 8 * 2**30
INIT_FREE = TOTAL_MEM  # nothing allocated before profiling; grows as weights load
PEAK = 512 * 2**20  # profiled LM activation peak
FALLBACK_PEAK = 256 * 2**20  # whole-profile fallback


def _gate_worker(language_peak_increase) -> SimpleNamespace:
    """A fake worker exposing only what determine_available_memory reads
    around the estimator / reserve branch."""
    cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None,
        resolved_gpu_memory_utilization=0.9,
        enable_extensible_kv_cache=False,
    )
    requested = int(0.9 * TOTAL_MEM)
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[9, 4096],
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=None,
    )
    worker = SimpleNamespace(
        vllm_config=vllm_config,
        cache_config=cache_config,
        model_config=SimpleNamespace(multimodal_config=None),
        parallel_config=SimpleNamespace(_api_process_count=1),
        init_snapshot=SimpleNamespace(free_memory=INIT_FREE, total_memory=TOTAL_MEM),
        requested_memory=requested,
        model_runner=SimpleNamespace(
            profile_run=lambda **k: None,
            model_memory_usage=4096,
            language_profile_peak_increase=language_peak_increase,
        ),
        _scoped_allocator_max_split=lambda **k: nullcontext(),
        randomize_dummy_inputs=False,
    )
    # Bind the real sizing function so the gate test exercises it verbatim.
    worker._prefill_graph_reserve = Worker._prefill_graph_reserve.__get__(worker)
    return worker


def _patch_gate(monkeypatch, toggle: bool, language_peak_increase=None) -> list:
    """Patch out the profiling context and gate inputs around the branch."""
    calls: list[str] = []

    def _mp(*_a, **_kw):
        calls.append("profile_run-called")
        return nullcontext(
            SimpleNamespace(
                torch_peak_increase=FALLBACK_PEAK,
                after_profile=SimpleNamespace(free_memory=INIT_FREE - 2**30),
                total_consumed=0,
                non_kv_cache_memory=2**30,
                transient_peak_headroom=0,
            )
        )

    monkeypatch.setattr(gpu_worker, "memory_profiling", _mp, raising=False)
    monkeypatch.setattr(
        gpu_worker.current_platform, "is_cuda_alike", lambda: True, raising=False
    )
    monkeypatch.setattr(
        gpu_worker.current_platform, "is_xpu", lambda: False, raising=False
    )
    monkeypatch.setattr(envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", False)
    monkeypatch.setattr(envs, "VLLM_PREFILL_GRAPH_RESERVE", toggle)
    return calls


def test_gate_off_reserves_zero(monkeypatch) -> None:
    # Knob off (default): the branch is not entered, estimate stays 0.
    calls = _patch_gate(monkeypatch, toggle=False, language_peak_increase=PEAK)
    worker = _gate_worker(PEAK)
    Worker.determine_available_memory(worker)  # type: ignore[arg-type]
    assert calls == ["profile_run-called"]
    assert worker.cudagraph_memory_estimate == 0
    # KV budget is the full requested minus profile consumption, with no
    # reserve subtracted.
    assert worker.available_kv_cache_memory_bytes == worker.requested_memory - 2**30


def test_gate_on_reserves_profiled_peak(monkeypatch) -> None:
    # Knob on: the branch sizes the reserve from the recorded LM peak.
    calls = _patch_gate(monkeypatch, toggle=True, language_peak_increase=PEAK)
    worker = _gate_worker(PEAK)
    Worker.determine_available_memory(worker)  # type: ignore[arg-type]
    assert calls == ["profile_run-called"]
    assert worker.cudagraph_memory_estimate == PEAK
    # The reserve is subtracted from the KV budget too.
    expected = worker.requested_memory - 2**30 - PEAK
    assert worker.available_kv_cache_memory_bytes == expected


def test_gate_on_falls_back_to_profile_peak(monkeypatch) -> None:
    # Knobs on, no recorded LM peak: the whole-profile peak increase is used.
    calls = _patch_gate(monkeypatch, toggle=True, language_peak_increase=None)
    worker = _gate_worker(None)
    Worker.determine_available_memory(worker)  # type: ignore[arg-type]
    assert calls == ["profile_run-called"]
    assert worker.cudagraph_memory_estimate == FALLBACK_PEAK
    expected = worker.requested_memory - 2**30 - FALLBACK_PEAK
    assert worker.available_kv_cache_memory_bytes == expected

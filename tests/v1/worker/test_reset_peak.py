# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the VLLM_GRAPH_RESERVE_RESET_PEAK knob in
GPUModelRunner.profile_run (estimator-off, profile-driven graph reserve path).

Semantics: the scratch measurement itself is gated — profile_run only
records language_profile_peak_increase = lm_peak - pre_lm_alloc from the
process peak stats when at least one reserve knob is on (VLLM_PREFILL_GRAPH_RESERVE
or VLLM_GRAPH_RESERVE_RESET_PEAK); with both off (default) it adds no
torch.accelerator memory calls and records None, i.e. base behavior. When
the reset knob is off but a gate is on, the running process peak is left
alone, so the stored value is an upper bound on the LM scratch (it still
includes whatever raised the peak during the encoder profile above, if
anything), which is a safe, conservative input to the graph-pool reserve
(over-reserving shrinks the KV budget; it does not fail the run). The
reset knob inverts the reset: when ON, profile_run runs
torch.accelerator.reset_peak_memory_stats right before the LM dummy
forward, zeroing the peak back to the current allocation, so the stored
value is the LM scratch on its own, measured from a clean baseline.

profile_run touches no GPU state here: the runner is driven unbound against
a fake and the torch.accelerator memory functions are monkeypatched, so
the suite runs on a CPU-only box.
"""

from types import SimpleNamespace

import vllm.envs as envs
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

A = 4 * 2**30  # allocated (weights + buffers) before the LM forward
ENCODER_PEAK = 7 * 2**30  # process peak after the encoder profile
LM_SCRATCH = 2 * 2**30  # the LM forward adds this on top of A


def _make_fakes(monkeypatch):
    """Record memory calls against a mini peak-stats model.

    torch.cuda semantics used here: the process peak is a running max; reset
    drops it back to the current allocation; the LM forward raises it to
    max(peak, A + LM_SCRATCH).
    """
    state = {"peak": ENCODER_PEAK}
    calls: list[str] = []

    def memory_stats(device):
        calls.append("memory_stats")
        return {
            "allocated_bytes.all.peak": state["peak"],
            "allocated_bytes.all.current": A,
        }

    def reset_peak_memory_stats(device):
        calls.append("reset")
        state["peak"] = A

    def synchronize(*a, **k):
        calls.append("sync")

    def dummy_run(*a, **k):
        state["peak"] = max(state["peak"], A + LM_SCRATCH)
        # profile_run asserts sample_hidden_states is not None on the last
        # PP rank; plain stand-ins keep that path exercised here.
        return (object(), object())

    monkeypatch.setattr(
        "torch.accelerator.memory_stats", memory_stats, raising=False
    )
    monkeypatch.setattr(
        "torch.accelerator.reset_peak_memory_stats", reset_peak_memory_stats,
        raising=False,
    )
    monkeypatch.setattr("torch.accelerator.synchronize", synchronize)
    monkeypatch.setattr(envs, "VLLM_GRAPH_RESERVE_RESET_PEAK", False)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            aux_output_config=SimpleNamespace(enabled=False)
        ),
        supports_mm_inputs=False,
        is_first_pp_rank=True,
        is_last_pp_rank=True,
        pooling_runner=None,
        device="cpu",
        max_num_tokens=64,
        _dummy_run=dummy_run,
        _dummy_sampler_run=lambda hs: None,
        reset_encoder_cache=lambda: None,
    )
    return runner, calls


def test_default_off_no_reset(monkeypatch) -> None:
    runner, calls = _make_fakes(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_PREFILL_GRAPH_RESERVE", False)
    GPUModelRunner.profile_run(runner)  # type: ignore[arg-type]

    # Default off: profile_run adds NO torch.accelerator memory calls
    # beyond the baseline sync, so a run without any reserve knob
    # behaves exactly like base (this is also what keeps the
    # __new__-built-runner harnesses in test_gpu_model_runner_v2.py
    # working: they carry no device).
    assert calls == ["sync"]
    # No measurement with both knobs off: nothing recorded.
    assert runner.language_profile_peak_increase is None


def test_prefill_gate_on_measures_without_reset(monkeypatch) -> None:
    runner, calls = _make_fakes(monkeypatch)
    monkeypatch.setattr(envs, "VLLM_PREFILL_GRAPH_RESERVE", True)
    GPUModelRunner.profile_run(runner)  # type: ignore[arg-type]

    # Reserve gate on, reset knob off: the measurement fires (pre-LM
    # read, sync, post-LM read) but no reset happens.
    assert calls == ["memory_stats", "sync", "memory_stats"]
    # No reset: the encoder bump is still in the running peak, so the
    # stored increase is peak - pre_lm_alloc, i.e. the upper bound on the
    # LM scratch (the encoder's contribution included).
    assert runner.language_profile_peak_increase == ENCODER_PEAK - A


def test_knob_on_resets_before_lm(monkeypatch) -> None:
    runner, calls = _make_fakes(monkeypatch)
    monkeypatch.setattr(
        envs, "VLLM_GRAPH_RESERVE_RESET_PEAK", True
    )
    GPUModelRunner.profile_run(runner)  # type: ignore[arg-type]

    # Knob ON: the peak reset fires right before the LM forward, after the
    # pre-LM read.
    assert calls == ["memory_stats", "reset", "sync", "memory_stats"]
    # Baseline zeroed to the current allocation, so the stored increase is
    # the LM scratch peak on its own.
    assert runner.language_profile_peak_increase == LM_SCRATCH


def test_env_defaults_and_true() -> None:
    import os

    handler = envs.environment_variables[
        "VLLM_GRAPH_RESERVE_RESET_PEAK"
    ]
    cases = {
        None: False,
        "0": False,
        "false": False,
        "no": False,
        "off": False,
        "": False,
        "1": True,
        "true": True,
        "yes": True,
        "on": True,
        " TRUE ": True,
    }
    for value, expected in cases.items():
        if value is None:
            os.environ.pop("VLLM_GRAPH_RESERVE_RESET_PEAK", None)
        else:
            os.environ["VLLM_GRAPH_RESERVE_RESET_PEAK"] = value
        assert handler() is expected, (
            f"VLLM_GRAPH_RESERVE_RESET_PEAK={value!r} -> "
            f"{handler()} (want {expected})"
        )
    os.environ.pop("VLLM_GRAPH_RESERVE_RESET_PEAK", None)


def test_prefill_reserve_env_defaults_and_true() -> None:
    import os

    handler = envs.environment_variables["VLLM_PREFILL_GRAPH_RESERVE"]
    cases = {
        None: False,
        "0": False,
        "false": False,
        "no": False,
        "off": False,
        "": False,
        "1": True,
        "true": True,
        "yes": True,
        "on": True,
        " TRUE ": True,
    }
    for value, expected in cases.items():
        if value is None:
            os.environ.pop("VLLM_PREFILL_GRAPH_RESERVE", None)
        else:
            os.environ["VLLM_PREFILL_GRAPH_RESERVE"] = value
        assert handler() is expected, (
            f"VLLM_PREFILL_GRAPH_RESERVE={value!r} -> "
            f"{handler()} (want {expected})"
        )
    os.environ.pop("VLLM_PREFILL_GRAPH_RESERVE", None)

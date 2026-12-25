# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dummy model execution restores the connector before returning or raising.

Port of 1Cat #1531 (594b15fd30). Adapted to this fork: _dummy_run wraps the call in
maybe_dummy_run_with_lora, which the stub must therefore provide.
"""
from types import SimpleNamespace
from unittest.mock import Mock, contextmanager

import numpy as np
import pytest

from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def _runner(execute):
    @contextmanager
    def _no_lora(*args, **kwargs):
        yield

    return SimpleNamespace(
        max_num_reqs=8,
        is_last_pp_rank=False,
        maybe_dummy_run_with_lora=_no_lora,
        lora_config=None,
        execute_model=execute,
        kv_connector=SimpleNamespace(set_disabled=lambda v: calls.append(v)),
    )


@pytest.mark.parametrize("is_profile", [False, True])
def test_failed_dummy_execution_restores_connector(is_profile):
    global calls
    calls = []
    error = RuntimeError("injected model failure")
    execute = Mock(side_effect=error)
    runner = _runner(execute)
    with pytest.raises(RuntimeError) as exc:
        GPUModelRunner._dummy_run(runner, 8, is_profile=is_profile)
    assert exc.value is error
    assert calls == [False], "connector must be re-enabled even when the model raised"


@pytest.mark.parametrize("is_profile", [False, True])
def test_successful_dummy_execution_restores_connector(is_profile):
    global calls
    calls = []
    execute = Mock(return_value=None)
    runner = _runner(execute)
    GPUModelRunner._dummy_run(runner, 8, is_profile=is_profile)
    assert calls == [False]


# NOTE (Bistromath, 2026-12-13): this file cannot be COLLECTED in the CPU-only
# venv (/opt/vllm-cpu) because importing
# vllm.v1.worker.gpu.model_runner pulls torchcodec, which needs libnvrtc.so.13.
# Verified environmental, not caused by the port: the same ImportError occurs at
# the unmerged baseline 6a571ec54. The fix was therefore verified by (a) an AST
# check that set_disabled(False) sits in a finally bound to the execute_model
# call, and (b) running the extracted control flow with an injected failure:
# calls == [False] on both the raising and the normal path. Needs a run on a
# machine with the CUDA extension built.

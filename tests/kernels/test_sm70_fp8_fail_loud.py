# SPDX-License-Identifier: Apache-2.0
"""Tests for the fail-loud startup guard on vendored SM70 production kernels
(csrc/sm70_prod, vllm._sm70_prod_C). Claude's review 2026-12-14 required one
test per fix:

  (a) a non-FP8 SM70 config starts with the extension ABSENT -- no false
      refusal. Before the fix, VLLM_SM70_FP8_TURBOMIND defaulting to "1"
      made EVERY SM70 start count as "requested", including the V100 GGUF
      expert-streaming path and any non-FP8 model.
  (b) a broken .so surfaces the loader's real message, not "missing [ops]".
      Before the fix, _load_sm70_prod swallowed ImportError and the operator
      saw "missing [ops]" for an undefined symbol / ABI mismatch / duplicate
      _C op clash (the 12-14 case).

CPU-safe by construction: no CUDA, no GPU, no real extension import -- the
module is exercised through monkeypatched loaders and a fake platform. These
run on hal too; the ai-2 / V100 parity window runs them with the real .so.

Run:
    pytest tests/kernels/test_sm70_fp8_fail_loud.py -v
"""

from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import patch

import pytest

MOD = "vllm.model_executor.layers.quantization.sm70_fp8_tm"


def _fresh_module():
    """Import sm70_fp8_tm with the global load state reset (the module caches
    _SM70_PROD_LOADED / _SM70_PROD_IMPORT_ERROR at import)."""
    if MOD in sys.modules:
        mod = sys.modules[MOD]
        mod._SM70_PROD_LOADED = False
        mod._SM70_PROD_IMPORT_ERROR = None
        return mod
    return importlib.import_module(MOD)


class _FakePlatform:
    """Cutlass-free stand-in for current_platform."""

    def __init__(self, capability: tuple[int, int] = (7, 0)):
        self._cap = capability

    def is_cuda(self) -> bool:
        return True

    def has_device_capability(self, cap: int) -> bool:
        # (7,0) device: has_device_capability(70) True, (80) False.
        # (8,x): all True. Int comparison on the leading digit.
        return self._cap[0] >= cap // 10


def _fake_quant_config(name: str = "fp8", weight_block_size=None):
    q = types.SimpleNamespace()
    q.get_name = lambda: name
    q.weight_block_size = weight_block_size
    return q


def _fake_vllm_config(quant_config):
    return types.SimpleNamespace(quant_config=quant_config)


def _patch_import(monkeypatch, exc):
    """Patch builtins.__import__ so ONLY vllm._sm70_prod_C raises `exc`;
    everything else falls through to the real importer (captured before the
    patch -- recursing through the patched __import__ blows the stack)."""
    real_import = __import__

    def _fake(name, *args, **kwargs):
        if name == "vllm._sm70_prod_C":
            raise exc
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _fake)


def _patch_absent_import(monkeypatch):
    _patch_import(
        monkeypatch, ModuleNotFoundError("No module named 'vllm._sm70_prod_C'")
    )


def _patch_broken_import(monkeypatch, msg):
    _patch_import(monkeypatch, ImportError(msg))


# (a) non-FP8 SM70 config, extension ABSENT -> starts, no refusal ---------


@pytest.mark.parametrize(
    "quant_config",
    [
        None,  # unquantized
        _fake_quant_config("gptq"),  # another FP8-less method
        _fake_quant_config("fp8", None),  # fp8 WITHOUT block quant
        _fake_quant_config("fp8", [64, 64]),  # fp8 with the wrong block size
    ],
    ids=["none", "gptq", "fp8-noblock", "fp8-block64"],
)
def test_non_fp8_sm70_starts_without_extension(
    monkeypatch, quant_config
):
    mod = _fresh_module()
    monkeypatch.delenv("VLLM_SM70_DFLASH2_LM_HEAD_FP8", raising=False)
    # the default env ("1") must NOT count as a request any more
    monkeypatch.delenv("VLLM_SM70_FP8_TURBOMIND", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform())
    # extension absent: ModuleNotFoundError must stay a silent no-op
    _patch_absent_import(monkeypatch)
    cfg = _fake_vllm_config(quant_config)
    # must not raise: the box starts on the non-TurboMind path
    mod.require_ops_or_fail(cfg)


def test_explicit_turbomind_env_alone_does_not_force_request(
    monkeypatch,
):
    """Neither the default nor an EXPLICIT VLLM_SM70_FP8_TURBOMIND=1 is a
    request (Claude: tie to ACTUAL use; the V100 GGUF expert-streaming path
    exports =1 and never runs the TurboMind GEMMs). The quant config /
    DFlash2 head decide."""
    mod = _fresh_module()
    monkeypatch.setenv("VLLM_SM70_FP8_TURBOMIND", "1")
    monkeypatch.delenv("VLLM_SM70_DFLASH2_LM_HEAD_FP8", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform())
    _patch_absent_import(monkeypatch)
    cfg = _fake_vllm_config(None)
    mod.require_ops_or_fail(cfg)  # no raise: env is not a request
    cfg2 = _fake_vllm_config(_fake_quant_config("gptq"))
    mod.require_ops_or_fail(cfg2)  # no raise: even explicit =1 + gptq


# (b) broken .so -> loader's real message, not "missing [ops]" ------------


def test_broken_so_message_is_the_loader_error(monkeypatch):
    mod = _fresh_module()
    monkeypatch.setenv("VLLM_SM70_FP8_TURBOMIND", "1")
    monkeypatch.delenv("VLLM_SM70_DFLASH2_LM_HEAD_FP8", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform())

    loader_msg = (
        "undefined symbol: _ZL30get_cuda_view_from_cpu_tensor"
        " (the duplicate _C op clash seen 12-14)"
    )

    _patch_broken_import(monkeypatch, loader_msg)
    cfg = _fake_vllm_config(_fake_quant_config("fp8", [128, 128]))
    with pytest.raises(RuntimeError) as excinfo:
        mod.require_ops_or_fail(cfg)
    text = str(excinfo.value)
    assert loader_msg in text, f"loader message lost: {text}"
    assert "FAILED TO LOAD" in text
    # the old failure mode is gone: no bare "missing [ops]" verdict
    assert "did not register; missing" not in text


def test_absent_so_keeps_missing_ops_verdict(monkeypatch):
    """Extension genuinely absent + actually requested: still loud, but with
    the build hint, not a fake loader failure."""
    mod = _fresh_module()
    monkeypatch.delenv("VLLM_SM70_FP8_TURBOMIND", raising=False)
    monkeypatch.delenv("VLLM_SM70_DFLASH2_LM_HEAD_FP8", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform())

    _patch_absent_import(monkeypatch)
    cfg = _fake_vllm_config(_fake_quant_config("fp8", [128, 128]))
    with pytest.raises(RuntimeError) as excinfo:
        mod.require_ops_or_fail(cfg)
    text = str(excinfo.value)
    assert "did not register" in text
    assert "setup_sm70_prod.py" in text
    assert "FAILED TO LOAD" not in text


def test_dflash2_fp8_lm_head_counts_as_request(monkeypatch):
    """The DFlash2 FP8 LM head is a second, explicit request path."""
    mod = _fresh_module()
    monkeypatch.setenv("VLLM_SM70_DFLASH2_LM_HEAD_FP8", "1")
    monkeypatch.delenv("VLLM_SM70_FP8_TURBOMIND", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform())

    _patch_absent_import(monkeypatch)
    cfg = _fake_vllm_config(None)
    with pytest.raises(RuntimeError) as excinfo:
        mod.require_ops_or_fail(cfg)
    assert "did not register" in str(excinfo.value)


def test_flash_attn_v100_request_is_explicit(monkeypatch):
    """The FLASH_ATTN_V100 pass goes through name=..., which requests
    regardless of the quant config (backend selection is the use)."""
    mod = _fresh_module()
    monkeypatch.delenv("VLLM_SM70_FP8_TURBOMIND", raising=False)
    monkeypatch.delenv("VLLM_SM70_DFLASH2_LM_HEAD_FP8", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform())

    _patch_absent_import(monkeypatch)
    cfg = _fake_vllm_config(None)
    with pytest.raises(RuntimeError) as excinfo:
        mod.require_ops_or_fail(cfg, name="require_sm70_prod_fa2_splitd")
    assert "Split-D" in str(excinfo.value)


def test_non_sm70_never_raises(monkeypatch):
    """sm >= 80 boxes: capability gate returns early even when requested."""
    mod = _fresh_module()
    monkeypatch.delenv("VLLM_SM70_FP8_TURBOMIND", raising=False)
    monkeypatch.setattr(mod, "current_platform", _FakePlatform((8, 0)))

    _patch_absent_import(monkeypatch)
    cfg = _fake_vllm_config(_fake_quant_config("fp8", [128, 128]))
    mod.require_ops_or_fail(cfg)  # no raise: not an SM70 box
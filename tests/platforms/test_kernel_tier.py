# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Selection and refusal tests for the VLLM_CPU_KERNEL_TIER knob."""

import builtins
import platform
from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.platforms.cpu import CpuPlatform

X86 = platform.machine() in ("x86_64", "amd64")


@pytest.fixture(autouse=True)
def _clear_tier_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_CPU_KERNEL_TIER", raising=False)
    # A lazily cached envs layer (if some other test enabled it) must not
    # pin the knob across tests.
    envs.disable_envs_cache()
    yield


def _set_flags(
    monkeypatch: pytest.MonkeyPatch,
    avx512: bool,
    avx2: bool,
    bf16: bool = False,
) -> None:
    monkeypatch.setattr(torch.cpu, "_is_avx512_supported", lambda: avx512)
    monkeypatch.setattr(torch.cpu, "_is_avx2_supported", lambda: avx2)
    monkeypatch.setattr(torch.cpu, "_is_avx512_bf16_supported", lambda: bf16)


# Detected flags (avx512, avx2, bf16) -> the (tier, module) the auto path
# has always selected. The default must keep picking exactly these.
AUTO_ARBOR = [
    (True, True, True, "avx512", "vllm._C"),
    (True, True, False, "avx512", "vllm._C_AVX512"),
    (True, False, False, "avx512", "vllm._C_AVX512"),
    (False, True, False, "avx2", "vllm._C_AVX2"),
    (False, False, False, "base", "vllm._C_BASE"),
]


@pytest.mark.parametrize(
    ("avx512", "avx2", "bf16", "tier", "module"),
    AUTO_ARBOR,
    ids=["512-plus-bf16", "512", "512-without-avx2", "avx2", "base"],
)
def test_auto_follows_detected_flags(
    monkeypatch: pytest.MonkeyPatch,
    avx512: bool,
    avx2: bool,
    bf16: bool,
    tier: str,
    module: str,
) -> None:
    # Knob unset (the fixture drops it) = the default case.
    _set_flags(monkeypatch, avx512, avx2, bf16)
    resolved_tier, why = CpuPlatform.resolve_kernel_tier()
    assert resolved_tier == tier
    assert why.startswith("auto:")
    assert CpuPlatform.kernel_module_for(resolved_tier) == module


@pytest.mark.parametrize(
    ("knob", "flags", "module"),
    [
        ("avx2", (True, True, False), "vllm._C_AVX2"),
        ("base", (True, True, True), "vllm._C_BASE"),
        ("base", (False, False, False), "vllm._C_BASE"),
        ("avx512", (True, True, False), "vllm._C_AVX512"),
        ("avx512", (True, False, False), "vllm._C_AVX512"),
    ],
    ids=[
        "force-below-capability",
        "base-on-rich-cpu",
        "base-on-bare-cpu",
        "512-without-bf16",
        "512-without-avx2",
    ],
)
def test_forced_tier_picks_the_forced_module(
    monkeypatch: pytest.MonkeyPatch,
    knob: str,
    flags: tuple[bool, bool, bool],
    module: str,
) -> None:
    _set_flags(monkeypatch, *flags)
    monkeypatch.setenv("VLLM_CPU_KERNEL_TIER", knob)
    tier, why = CpuPlatform.resolve_kernel_tier()
    assert tier == knob
    assert why == "forced by VLLM_CPU_KERNEL_TIER"
    assert CpuPlatform.kernel_module_for(tier) == module


@pytest.mark.parametrize(
    ("knob", "flags", "flag"),
    [
        ("avx512", (False, False, False), "AVX512"),
        ("avx512", (False, True, False), "AVX512"),
        ("avx2", (False, False, False), "AVX2"),
    ],
    ids=["512-on-bare-cpu", "512-on-avx2-cpu", "avx2-on-bare-cpu"],
)
def test_forced_tier_refuses_missing_flag(
    monkeypatch: pytest.MonkeyPatch,
    knob: str,
    flags: tuple[bool, bool, bool],
    flag: str,
) -> None:
    # A forced tier the CPU cannot run is refused at startup with the
    # missing flag named. It must never get as far as a SIGILL.
    _set_flags(monkeypatch, *flags)
    monkeypatch.setenv("VLLM_CPU_KERNEL_TIER", knob)
    with pytest.raises(RuntimeError, match=f"no {flag} support"):
        CpuPlatform.resolve_kernel_tier()


def test_invalid_knob_value_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_flags(monkeypatch, True, True, False)
    monkeypatch.setenv("VLLM_CPU_KERNEL_TIER", "sse41")
    with pytest.raises(ValueError, match="auto, avx512, avx2, base"):
        CpuPlatform.resolve_kernel_tier()


def _stub_kernel_imports(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    imported: list[str] = []
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("vllm._C"):
            imported.append(name)
            return SimpleNamespace(kernel_stub=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    return imported


@pytest.mark.skipif(not X86, reason="x86-only kernel tier path")
def test_import_kernels_auto_prefers_full_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_flags(monkeypatch, True, True, True)
    imported = _stub_kernel_imports(monkeypatch)
    CpuPlatform.import_kernels()
    assert imported == ["vllm._C"]


@pytest.mark.skipif(not X86, reason="x86-only kernel tier path")
def test_import_kernels_forced_base_on_bare_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Forced base lands on any x86 CPU: no flag check, import attempted.
    _set_flags(monkeypatch, False, False, False)
    monkeypatch.setenv("VLLM_CPU_KERNEL_TIER", "base")
    imported = _stub_kernel_imports(monkeypatch)
    CpuPlatform.import_kernels()
    assert imported == ["vllm._C_BASE"]

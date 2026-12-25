# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime requirements for the Qwen4Exp CPU implementation."""

from typing import TYPE_CHECKING

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum
from vllm.triton_utils import HAS_TRITON

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def qsa_cpu_kernel_isa() -> str | None:
    """ISA of the QSA kernels in the loaded CPU extension, None without them.

    The AVX2 + FMA build (csrc/cpu/sgl-kernels/qsa_avx2.cpp) names itself
    through the `qsa_cpu_kernel_isa` op; the AMX build has no such op.
    """
    if not hasattr(torch.ops._C, "qsa_sparse_attention_cpu"):
        return None
    if hasattr(torch.ops._C, "qsa_cpu_kernel_isa"):
        return torch.ops._C.qsa_cpu_kernel_isa()
    return "amx"


def verify_qsa_kernel_isa() -> str:
    """Require QSA kernels this CPU can run; return their ISA.

    tetnic 2026-12-23: AMX is no longer the only accepted ISA. A CPU without
    AMX passes when the loaded extension tier carries the AVX2 + FMA kernels.
    """
    isa = qsa_cpu_kernel_isa()
    if isa is None:
        raise NotImplementedError(
            "Qwen4Exp CPU support requires the QSA kernels (AMX, or AVX2+FMA), "
            "which this vLLM build does not include."
        )
    if isa == "amx":
        if not torch.cpu._is_amx_tile_supported():
            raise NotImplementedError(
                "Qwen4Exp CPU support: this vLLM build carries the AMX QSA "
                "kernels but the CPU has no AMX. On a CPU without AMX it needs "
                "an extension tier with the AVX2+FMA QSA kernels."
            )
        return isa
    if isa == "avx2":
        if not torch.cpu._is_avx2_supported():
            raise NotImplementedError(
                "Qwen4Exp CPU support requires an x86-64 CPU with AMX, or with "
                "AVX2 and FMA."
            )
        return isa
    raise NotImplementedError(
        f"Qwen4Exp CPU support: unknown QSA kernel ISA {isa!r} in this vLLM build."
    )


def verify_cpu_config(vllm_config: "VllmConfig") -> None:
    """Reject runtime configurations unsupported by Qwen4Exp on CPU."""
    if current_platform.get_cpu_architecture() != CpuArchEnum.X86:
        raise NotImplementedError("Qwen4Exp CPU support currently requires x86-64.")
    verify_qsa_kernel_isa()
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        raise NotImplementedError(
            "Qwen4Exp CPU support does not support pipeline parallelism."
        )
    if is_conv_state_dim_first():
        raise NotImplementedError(
            "Qwen4Exp CPU support requires the default (state_len, dim) SSM "
            "conv-state layout; unset VLLM_SSM_CONV_STATE_LAYOUT."
        )
    spec_config = vllm_config.speculative_config
    if spec_config is not None:
        if spec_config.method not in ("mtp", "ngram"):
            raise NotImplementedError(
                "Qwen4Exp CPU speculative decoding supports only the 'mtp' and "
                f"'ngram' methods, got {spec_config.method!r}."
            )
        if spec_config.index_share_for_mtp_iteration:
            raise NotImplementedError(
                "Qwen4Exp CPU MTP does not support index_share_for_mtp_iteration."
            )
    if vllm_config.lora_config is not None:
        raise NotImplementedError("Qwen4Exp CPU support does not yet support LoRA.")
    if vllm_config.model_config.dtype != torch.bfloat16:
        raise NotImplementedError("Qwen4Exp CPU support currently requires BF16.")
    if vllm_config.parallel_config.use_sequence_parallel_moe:
        raise NotImplementedError(
            "Qwen4Exp CPU support does not support sequence-parallel MoE."
        )
    if vllm_config.cache_config is not None and vllm_config.cache_config.use_replayssm:
        raise NotImplementedError("Qwen4Exp CPU support does not support ReplaySSM.")
    if not HAS_TRITON:
        raise ValueError(
            "Qwen4Exp on CPU requires Triton with an active CPU backend. "
            "Use the official x86 CPU build or image containing Triton-CPU."
        )
    multimodal_config = vllm_config.model_config.multimodal_config
    if multimodal_config is not None and not multimodal_config.language_model_only:
        raise NotImplementedError(
            "Qwen4Exp CPU support is text-only; pass --language-model-only."
        )

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp on the CPU / Vulkan platforms.

The model code is shared with nvidia/ (GDN, MoE and attention are the same
as Qwen3.5/3.6); only its GPU-only helpers are swapped for the torch
versions in this package. ``install()`` must run before the model is built.
"""

import os

import torch

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    from vllm.logger import init_logger

    from ..common import ngram_embedding as common_ng
    from ..nvidia import hyperconnection as hcmod
    from ..nvidia import model as modelmod
    from ..nvidia import ngram_embedding as ngmod
    from ..nvidia import ple_layer as plemod
    from . import hc_torch, ple_torch
    from .model_state import Qwen4ExpCPUModelState
    from .ngram_gguf import Qwen4ExpPLEGGUFRowEmbedding

    for name in ("grouped_gemma_rmsnorm", "hc_combine", "hc_combine_norm", "hc_gate_mix", "hc_silu"):
        setattr(hcmod, name, getattr(hc_torch, name))
    for name in (
        "hc_down_silu_sm100_supported",
        "hc_up_gate_mix_small_m_supported",
        "hc_up_gate_mix_tcgen05_supported",
        "hc_up_gate_mix_triton_supported",
    ):
        setattr(hcmod, name, lambda *a, **k: False)
    plemod.ple_conv = ple_torch.ple_conv
    plemod.ple_gate = ple_torch.ple_gate
    # Every table class the selector in Qwen4ExpNGramEmbedding can pick (the
    # host-staged base is left alone: forward() treats it as a staged table).
    for name in (
        "Qwen4ExpPLEDeviceEmbedding",
        "Qwen4ExpPLEPinnedHostEmbedding",
        "Qwen4ExpPLEHostMemoryEmbedding",
        "Qwen4ExpPLESharedHostEmbedding",
        "Qwen4ExpPLEDiskOffloadEmbedding",
        "Qwen4ExpPLEPoolEmbedding",
    ):
        setattr(ngmod, name, Qwen4ExpPLEGGUFRowEmbedding)
    modelmod.request_hc_down_silu_warmup = lambda *a, **k: None
    _install_hc_f32_gemm(hcmod, hc_torch)

    method_cls = common_ng.Qwen4ExpPLEEmbeddingMethod
    original = method_cls.from_quant_config  # a staticmethod

    def from_quant_config(quant_config, prefix, embedding_dtype=None):
        try:
            return original(quant_config, prefix, embedding_dtype)
        except ValueError:
            # GGUF and other loaders the GPU code does not know: the CPU table
            # dequantises its own rows.
            return common_ng.Qwen4ExpPLEUnquantizedEmbeddingMethod()

    method_cls.from_quant_config = staticmethod(from_quant_config)

    for cls in (modelmod.Qwen4ExpForCausalLM, modelmod.Qwen4ExpForConditionalGeneration):
        cls.get_cpu_model_state_cls = staticmethod(lambda: Qwen4ExpCPUModelState)
    _installed = True
    init_logger(__name__).info("Qwen4Exp: CPU ops installed (torch HC, PLE gate/conv, GGUF PLE table)")


# Prefill-sized batches above this run the HC projections as f32 CPU GEMMs.
HC_F32_MIN_TOKENS = int(os.environ.get("VLLM_QWEN4_HC_F32_MIN_TOKENS", "9"))


def _install_hc_f32_gemm(hcmod, hc_torch) -> None:
    """HC down|inject and up projections as f32 CPU GEMMs for T >= HC_F32_MIN_TOKENS.

    On the 5900HX at T=2048 a bf16 CPU GEMM of these shapes takes ~300 ms and the
    Vulkan dense path ~400 ms (64 MB of activations each way per call, 160 calls per
    prefill step); f32 on the CPU takes 55-75 ms. Weights are cast per call (8 MB,
    no resident f32 copy). Outputs are rounded to the activation dtype exactly where
    the Linear would round them. Smaller batches (decode fallback) keep the module
    call. VLLM_QWEN4_HC_F32_MIN_TOKENS=0 disables.
    """
    import torch.nn.functional as F  # noqa: N812

    GR = hcmod.GatedResidual
    orig_down, orig_up = GR._down_and_inject, GR._up_gate_mix
    if HC_F32_MIN_TOKENS <= 0:
        return

    def _lin(mod, x):
        if not isinstance(mod, hcmod.ReplicatedLinear) and not isinstance(mod, hcmod.MergedColumnParallelLinear):
            return None  # LoRA or other wrappers: keep their own forward
        w = getattr(mod, "weight", None)
        if w is None or w.numel() == 0 or w.dim() != 2 or getattr(mod, "bias", None) is not None:
            return None
        return F.linear(x.to(torch.float32), w.to(torch.float32)).to(x.dtype)

    def _down_and_inject(self, xn):
        if xn.shape[0] < HC_F32_MIN_TOKENS:
            return orig_down(self, xn)
        mod = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        y = _lin(mod, xn)
        if y is None:
            return orig_down(self, xn)
        if not self.use_combine:
            return hc_torch.hc_silu(y, self.hc_count), None
        lowrank, injection, _ = y.split([self.hc_lowrank, self.hc_count, self.pad_size], dim=-1)
        return hc_torch.hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank, xn):
        if xn.shape[0] < HC_F32_MIN_TOKENS:
            return orig_up(self, lowrank, xn)
        gate = _lin(self.input_mix_weight_up, lowrank)
        if gate is None:
            return orig_up(self, lowrank, xn)
        return hc_torch.hc_gate_mix(xn, gate, self.hc_count)

    GR._down_and_inject = _down_and_inject
    GR._up_gate_mix = _up_gate_mix

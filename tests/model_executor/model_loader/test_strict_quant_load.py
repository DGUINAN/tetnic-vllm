# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from torch import nn

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.model_loader.weight_utils import (
    check_quantized_weights_loaded,
)


def _linear(quant_method, *param_names):
    # Bypass LinearBase.__init__ (needs a TP group); only the type,
    # quant_method and parameters matter to the check.
    layer = LinearBase.__new__(LinearBase)
    nn.Module.__init__(layer)
    layer.quant_method = quant_method
    for name in param_names:
        layer.register_parameter(name, nn.Parameter(torch.empty(1)))
    return layer


def _model():
    model = nn.Module()
    fp8 = Fp8LinearMethod.__new__(Fp8LinearMethod)
    model.proj = _linear(fp8, "weight", "weight_scale_inv")
    model.conv = _linear(fp8, "weight", "weight_scale_inv", "input_scale")
    model.plain = _linear(UnquantizedLinearMethod(), "weight")
    return model


def test_fp8_layer_without_scale_fails(monkeypatch):
    monkeypatch.setenv("VLLM_STRICT_QUANT_LOAD", "1")
    # BF16 conv weight in an FP8 checkpoint: weight copied, no scale loaded.
    loaded = {"proj.weight", "proj.weight_scale_inv", "conv.weight"}
    with pytest.raises(ValueError, match="conv.weight_scale_inv"):
        check_quantized_weights_loaded(_model(), loaded)


def test_complete_fp8_checkpoint_passes(monkeypatch):
    monkeypatch.setenv("VLLM_STRICT_QUANT_LOAD", "1")
    # input_scale (dynamic activations) and unquantized layers are not required.
    loaded = {
        "proj.weight",
        "proj.weight_scale_inv",
        "conv.weight",
        "conv.weight_scale_inv",
    }
    check_quantized_weights_loaded(_model(), loaded)


def test_knob_off_skips_check(monkeypatch):
    monkeypatch.setenv("VLLM_STRICT_QUANT_LOAD", "0")
    check_quantized_weights_loaded(_model(), set())

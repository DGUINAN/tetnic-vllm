# U8 repro (run with PYTHONPATH=<vllm main checkout>, CPU only).
# Stub the CUDA-only flash-attn package so the CPU repro imports upstream code.
import sys, types
m = types.ModuleType("vllm.vllm_flash_attn"); m.__path__ = []
def _ga(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return lambda *a, **k: None
m.__getattr__ = _ga
sys.modules["vllm.vllm_flash_attn"] = m
import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

layer = LinearBase.__new__(LinearBase); nn.Module.__init__(layer)
layer.quant_method = Fp8LinearMethod.__new__(Fp8LinearMethod)
for n in ("weight", "weight_scale_inv"):
    layer.register_parameter(n, nn.Parameter(torch.empty(1), requires_grad=False))
model = nn.Module(); model.proj = layer
loaded = {"proj.weight"}  # BF16 weight copied in, weight_scale_inv never loaded
loader = DefaultModelLoader.__new__(DefaultModelLoader)
try:
    loader.track_weights_loading(model, loaded)
    print("UPSTREAM: no error -> missing proj.weight_scale_inv is not reported (BUG)")
except ValueError as e:
    print("UPSTREAM raised:", e)

# Same miss on an UNQUANTIZED linear: also not reported, because
# QuantizeMethodBase defines process_weights_after_loading, so the exemption
# in track_weights_loading matches every module that has a quant_method.
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
plain = LinearBase.__new__(LinearBase); nn.Module.__init__(plain)
plain.quant_method = UnquantizedLinearMethod()
plain.register_parameter("weight", nn.Parameter(torch.empty(1), requires_grad=False))
m2 = nn.Module(); m2.proj = plain
try:
    loader.track_weights_loading(m2, set())
    print("UNQUANTIZED: no error -> missing proj.weight is not reported (BUG)")
except ValueError as e:
    print("UNQUANTIZED raised:", e)

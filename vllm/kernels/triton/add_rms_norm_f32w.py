# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused residual-add + RMSNorm with an FP32 weight and 16-bit activations.

GemmaRMSNorm (Qwen3.5/3.6, Gemma) hands ``weight.float() + 1`` to
``ir.ops.fused_add_rms_norm``. The vllm_c kernel needs weight.dtype ==
x.dtype, so without inductor (eager prefill outside the compiled ranges) the
op falls back to ``native``: ~12 separate elementwise/reduce kernels per call.
On one V100 at 32k prefill that is ~1.5 ms per norm, ~4% of the prefill.

Same math as ``native``: s = f32(x) + f32(residual); residual_out = f16(s);
y = s * rsqrt(mean(s^2) + eps) * w (f32); out = f16(y). Only the order of the
fp32 sum in mean(s^2) differs.

Provider ``triton_f32w``. It only claims calls outside torch.compile tracing
and with at least VLLM_TRITON_ADD_RMS_NORM_MIN_ROWS rows (default 64), so the
compiled / CUDA-graph decode path keeps its current kernels bit for bit.
Enabled on SM70 by VLLM_SM70_TRITON_ADD_RMS_NORM=1 (see platforms/cuda.py).
"""

import os

import torch
from torch import Tensor

from vllm import ir
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton

_MIN_ROWS = int(os.environ.get("VLLM_TRITON_ADD_RMS_NORM_MIN_ROWS", "64"))
_MAX_COLS = 16384


@triton.jit
def _add_rms_norm_f32w_kernel(
    x_ptr,
    r_ptr,
    w_ptr,
    stride_x,
    stride_r,
    n_cols,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    tl.store(r_ptr + row * stride_r + offs, s.to(r_ptr.dtype.element_ty), mask=mask)
    var = tl.sum(s * s, axis=0) / n_cols
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    y = s * tl.rsqrt(var + eps) * w
    tl.store(x_ptr + row * stride_x + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


def _supports(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> bool:
    if torch.compiler.is_compiling():
        return False
    return (
        variance_size is None
        and weight is not None
        and weight.dtype == torch.float32
        and x.dtype in (torch.float16, torch.bfloat16)
        and x_residual.dtype == x.dtype
        and x.dim() == 2
        and x.shape == x_residual.shape
        and x.shape[0] >= _MIN_ROWS
        and x.shape[1] <= _MAX_COLS
        and x.stride(-1) == 1
        and x_residual.stride(-1) == 1
        and weight.is_contiguous()
    )


@ir.ops.fused_add_rms_norm.register_impl(
    "triton_f32w",
    supported=HAS_TRITON and current_platform.is_cuda(),
    supports_args=_supports,
    inplace=True,
)
def fused_add_rms_norm_f32w(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    _add_rms_norm_f32w_kernel[(n_rows,)](
        x,
        x_residual,
        weight,
        x.stride(0),
        x_residual.stride(0),
        n_cols,
        epsilon,
        BLOCK=block,
        num_warps=8 if block >= 4096 else 4,
    )
    return x, x_residual
